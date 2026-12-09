"""
EduAgent 知识库构建脚本。

将本地教学文档（PDF / Markdown）转为可检索向量，写入 Milvus。

流水线（五步）：
  1. 读取文档（PDF / Markdown）
  2. 按文件类型智能分块（PDF 按页+长度；Markdown 按标题+长度）
  2.5 Contextual RAG：LLM 为每个 chunk 生成「在全文中的位置」描述（可选）
  3. BGE-M3 嵌入（dense 语义向量 + sparse 词级权重，双路检索）
  4. 写入 Milvus（knowledge_domain Collection，upsert 幂等）

设计要点：
  - document_id 必须在「更新同一文档」时复用，否则会留下旧向量垃圾数据
  - chunk_id 由内容+文档+序号生成，内容不变则主键不变，支持幂等重建
  - Contextual RAG 把「这段在哪」拼进正文再嵌入，改善短 chunk 的检索命中率

用法：
  直接运行本文件，或在代码中调用 await build_pipeline(...)。
"""

import asyncio
import sys
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径引导：本脚本在 scripts/ 下，backend 包在项目根目录。
# 直接 python scripts/xxx.py 时，sys.path 默认不含项目根，需手动插入。
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
)

from backend.core.knowledge_base import (
    BGEMEmbedder,
    DocumentChunk,
    KnowledgeBaseClient,
    generate_chunk_id,
)
from backend.core.llm_factory import get_llm

# ── 模块级分块器（单例，避免每次调用反复创建）──────────────────────────
# Markdown：按 # ~ #### 标题切分；strip_headers=False 保留标题原文在正文中，
# 同时把标题层级写入 metadata（H1~H4），便于溯源展示。
_MD_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "H1"),
        ("##", "H2"),
        ("###", "H3"),
        ("####", "H4"),
    ],
    strip_headers=False,  # True 会从正文删掉标题行，检索时反而丢失关键词
)

# PDF / 纯文本：按段落 → 换行 → 句号 → 逗号 递归切分（中文友好顺序）
# chunk_size=512：约等于一段教学说明的长度，检索粒度适中
# chunk_overlap=100：相邻块重叠，减轻「答案正好被切断」的问题
_CHAR_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=100,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)

# BGE-M3 批量推理大小：越大吞吐越高，但显存占用更高；12 为常见经验值
BATCH_SIZE = 12
# Contextual RAG 并发上限：防止同时打爆 LLM API 限流 / 触发 429
MAX_CONTEXT_CONCURRENCY = 5

# Contextual RAG 提示词：
# 输入「全文参考 + 当前 chunk」，输出一句定位描述（不输出其他废话）。
# 该描述会拼到 chunk 正文前方，再一起做向量嵌入，使向量同时编码
# 「在哪里」和「说了什么」，对短段落、标题碎片特别有效。
CONTEXTUAL_CHUNK_PROMPT = """\
<document>
{document_text}
</document>

以下是需要在整个文档中定位的 chunk：
<chunk>
{chunk_content}
</chunk>

请用一句简洁的中文，描述这段内容在整个文档中的位置和作用，以便改善检索效果。
只输出这一句描述，不要加任何前缀或标签。"""


def load_document(file_path: str) -> list[Document]:
    """
    统一文档加载入口：根据扩展名选择 Loader，返回 LangChain Document 列表。

    功能点：
      1. 校验文件是否存在，不存在则抛 FileNotFoundError
      2. PDF（.pdf）→ PyPDFLoader，按页加载，每页一个 Document
      3. Markdown（.md / .markdown）→ TextLoader(utf-8)，整篇一个 Document
      4. 其他扩展名 → ValueError，并提示可用 markitdown 先转成 .md

    Args:
        file_path: 待加载文件的绝对或相对路径

    Returns:
        list[Document]：page_content 为正文，metadata 含 source 等字段
    """
    # todo 1.获取文件的路径
    path = Path(file_path)
    if not path.exists(): # 判断指定路径下的文件是否存在
        raise FileNotFoundError(f"文件不存在：{file_path}")
    # todo 2.获取指定文件的类型
    ext = path.suffix.lower()

    # todo 3.根据文件的类型，路由不同的解析方式
    # PDF：按页拆成多个 Document；后续 split_pdf_documents 会再按长度切
    if ext == ".pdf":
        pages = PyPDFLoader(file_path).load()
        print(f"  [PDF] 加载完成：{len(pages)} 页 ← {path.name}")
        return pages

    # Markdown：整文件一个 Document；标题切分在 split_markdown_documents 中完成
    if ext in (".md", ".markdown"):
        docs = TextLoader(file_path, encoding="utf-8").load()
        print(f"  [MD]  加载完成：{len(docs[0].page_content)} 字符 ← {path.name}")
        return docs

    # Word/PPT 等不直接支持：先用 markitdown 转成 .md 再导入
    raise ValueError(
        f"不支持的文件类型：{ext}\n"
        f"当前支持：.pdf / .md / .markdown\n"
        f"提示：可用 markitdown 将 Word/PPT 转换为 .md 后再导入"
    )


# pdf文件的切分
def split_pdf_documents(pages: list[Document]) -> list[Document]:
    """
    PDF 专用分块：过滤无效页后，用 RecursiveCharacterTextSplitter 切分。

    功能点：
      1. 过滤空白/过短页（内容 strip 后 ≤20 字符），跳过图片页、扫描件空页
      2. 按 chunk_size=512、overlap=100 递归切分
      3. 为每个 chunk 写入 source_name（格式：`文件名 第N页`），供检索结果展示
      4. 打印过滤页数与最终 chunk 数量

    Args:
        pages: PyPDFLoader 返回的按页 Document 列表

    Returns:
        分块后的 list[Document]，metadata 含 source_name
    """
    # 过滤空页：扫描件/纯图页 OCR 失败时几乎无文本，留下只会污染检索
    non_empty_pages = [p for p in pages if len(p.page_content.strip()) > 20]
    skipped = len(pages) - len(non_empty_pages)
    if skipped > 0:
        print(f"  过滤空页：{skipped} 页（图片/扫描件页）")

    # 在「有效页」上再按长度切；metadata（含 page、source）会继承到子 chunk
    chunks = _CHAR_SPLITTER.split_documents(non_empty_pages)

    # 为检索 UI 组装人类可读来源：如「Java讲义 第3页」
    for chunk in chunks:
        filename = Path(chunk.metadata.get("source", "未知文件")).stem
        # PyPDFLoader 的 page 从 0 起，展示给用户时 +1
        page_num = chunk.metadata.get("page", 0) + 1
        chunk.metadata["source_name"] = f"{filename} 第{page_num}页"

    print(f"  [PDF] 分块完成：{len(non_empty_pages)} 页 → {len(chunks)} 个 chunk")
    return chunks


# md文件的切分
def split_markdown_documents(
    docs: list[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 100,
) -> list[Document]:
    """
    Markdown 专用分块：两阶段切分，保留标题层级到 metadata。

    功能点：
      1. 阶段一：MarkdownHeaderTextSplitter 按 #~#### 切成「章节块」，
         H1~H4 写入 metadata，便于溯源
      2. 回填 source 路径（HeaderSplitter 不会自动继承原 Document.metadata）
      3. 阶段二：MarkdownTextSplitter 对过长章节再按长度切分，避免单块过大
      4. 组装 source_name（格式：`文件名 > H1 > H2 > ...`），供检索展示

    Args:
        docs:           load_document 返回的 Markdown Document 列表
        chunk_size:     二次切分目标长度（默认 512；代码多时可调大）
        chunk_overlap:  块间重叠字符数，减轻切分导致的语义断裂

    Returns:
        分块后的 list[Document]，metadata 含 H1~H4、source_name
    """
    # TODO ── 阶段一：按标题切成「章节块」────────────────────────────────
    # split_text 只吃纯字符串，不会带上原 Document 的 metadata，
    # 因此必须手动把 source 路径写回每个 section。
    header_chunks: list[Document] = []
    for doc in docs:
        sections = _MD_HEADER_SPLITTER.split_text(doc.page_content)
        source_path = doc.metadata.get("source", "")
        for section in sections:
            section.metadata["source"] = source_path  # 回填路径，供后续 source_name
        header_chunks.extend(sections)

    # TODO ── 阶段二：过长章节再按长度切分──────────────────────────────
    # 阶段一按标题切分后，单个 section 仍可能很长
    # （如整章代码、长表格、无子标题的大段正文）。
    # MarkdownTextSplitter 会：
    #   - 优先在 Markdown 结构边界切分（空行、列表项、代码块等）
    #   - 仍超长时，再按 chunk_size / chunk_overlap 做长度切分
    # split_documents 会继承 header_chunks 的 metadata（H1~H4、source），
    # 同一章节切出的子块共享同一组标题信息。
    splitter = MarkdownTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    final_chunks = splitter.split_documents(header_chunks)

    # ── 组装可读来源路径，供检索结果展示与人工溯源────────────────
    # 例："Java讲义 > 第三章 集合 > HashMap 原理"
    for chunk in final_chunks:
        source_path = chunk.metadata.get("source", "")
        # 取文件名（不含扩展名），如 "Java讲义.md" → "Java讲义"
        filename = Path(source_path).stem if source_path else "未知文件"
        # 按 H1→H4 顺序收集标题链；空标题跳过，避免 " > > " 这类无效路径
        parts = [
            chunk.metadata.get("H1", ""),
            chunk.metadata.get("H2", ""),
            chunk.metadata.get("H3", ""),
            chunk.metadata.get("H4", ""),
            chunk.metadata.get("H5", ""),
            chunk.metadata.get("H6", ""),
        ]
        parts = [p for p in parts if p]
        # 有标题：文件名 > 一级 > 二级 …；无标题（纯正文文件）：仅文件名
        chunk.metadata["source_name"] = (
            f"{filename} > {' > '.join(parts)}" if parts else filename
        )

    print(f"  [MD]  分块完成：{len(docs)} 个文件 → {len(final_chunks)} 个 chunk")
    return final_chunks


def split_documents(docs: list[Document], file_path: str) -> list[Document]:
    """
    统一分块入口：根据文件扩展名路由到 PDF / Markdown 分块策略。

    功能点：
      1. 读取 file_path 后缀判断类型
      2. .pdf → split_pdf_documents
      3. .md / .markdown → split_markdown_documents
      4. 其他类型 → ValueError

    Args:
        docs:      load_document 的返回值
        file_path: 原文件路径（仅用于判断扩展名，不必再次读盘）

    Returns:
        分块后的 list[Document]
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return split_pdf_documents(docs)
    if ext in (".md", ".markdown"):
        return split_markdown_documents(docs)
    raise ValueError(f"不支持的文件类型：{ext}")


def embed_chunks(
    chunks: list[Document],
    course_id: str,
    document_id: str,
    tenant_id: str = "tenant_default",
    version: str = "1.0",
) -> list[DocumentChunk]:
    """
    对分块结果做 BGE-M3 嵌入，组装为可写入 Milvus 的 DocumentChunk 列表。

    功能点：
      1. 通过 BGEMEmbedder 单例加载模型（进程内只加载一次）
      2. 按 BATCH_SIZE 分批推理，控制显存并减少单次开销
      3. 每批同时得到 dense（1024 维语义向量）与 sparse（词级权重字典）
      4. 用 generate_chunk_id 生成稳定主键（内容+位置不变则 ID 不变，支持幂等）
      5. 写入 course_id / document_id / tenant_id / version 等业务字段
      6. 打印嵌入进度与完成数量

    Args:
        chunks:      split_documents（或经 add_context 增强后）的 Document 列表
        course_id:   所属课程 UUID
        document_id: 文档 UUID；更新同一文档时应复用，便于幂等重建
        tenant_id:   租户 ID，Milvus 多租户过滤用
        version:     课程/文档版本号

    Returns:
        list[DocumentChunk]，可直接交给 write_to_milvus
    """
    # 单例：BGE-M3 模型较重，进程内只加载一次，后续调用直接复用
    embedder = BGEMEmbedder.get_instance()
    all_doc_chunks: list[DocumentChunk] = []
    total = len(chunks)

    #TODO 分批推理：避免一次性把全部文本塞进 GPU 导致 OOM
    for batch_start in range(0, total, BATCH_SIZE):
        # todo 1.获取指定batchsize的数据
        batch = chunks[batch_start: batch_start + BATCH_SIZE]
        texts = [c.page_content for c in batch]
        # todo 2.dense：语义相似度检索；sparse：关键词/BM25 风格检索；二者可融合
        dense_vecs, sparse_vecs = embedder.encode(texts, batch_size=BATCH_SIZE)
        # todo 3.拼接milvus表数据结构DocumentChunk
        for i, (chunk, dense, sparse) in enumerate(zip(batch, dense_vecs, sparse_vecs)):
            global_index = batch_start + i  # 在整篇文档中的顺序编号（从 0 起）
            all_doc_chunks.append(DocumentChunk(
                # 主键稳定：同内容+同 document_id+同序号 → 同 ID → upsert 可覆盖
                id=generate_chunk_id(chunk.page_content, document_id, global_index),
                content=chunk.page_content,
                embedding=dense,
                sparse_embedding=sparse,
                course_id=course_id,
                document_id=document_id,
                source_name=chunk.metadata.get("source_name", ""),
                # chunk_type 预留扩展（如 code / table）；默认 text
                chunk_type=chunk.metadata.get("chunk_type", "text"),
                chunk_index=global_index,
                version=version,
                tenant_id=tenant_id,
            ))

        done = min(batch_start + BATCH_SIZE, total)
        print(f"  嵌入进度：{done}/{total}")

    print(f"  嵌入完成：{len(all_doc_chunks)} 个 DocumentChunk")
    return all_doc_chunks

# TODO 检索模块优化点：为单个 chunk 调用 LLM，生成一句「在全文中的位置与作用」描述。
async def generate_chunk_context(
    llm,
    document_text: str,
    chunk_content: str,
    semaphore: asyncio.Semaphore,
) -> str:
    """
    为单个 chunk 调用 LLM，生成一句「在全文中的位置与作用」描述。

    功能点：
      1. 通过 semaphore 限流，最多 MAX_CONTEXT_CONCURRENCY 个请求并行
      2. 用 CONTEXTUAL_CHUNK_PROMPT 填入全文摘要 + 当前 chunk
      3. 异步调用 llm.ainvoke，兼容 resp.text / resp.content 两种返回
      4. 失败时打印 warning 并返回空串，调用方保留原始 chunk（降级）

    Args:
        llm:           get_llm("qa") 得到的 LLM 实例
        document_text: 全文参考（通常已截断至 8000 字）
        chunk_content: 当前 chunk 原文
        semaphore:     并发限流信号量

    Returns:
        一句中文定位描述；失败则为 ""
    """
    # 拿到「通行证」才发请求；超出并发上限的任务会在此排队
    async with semaphore:
        try:
            prompt = CONTEXTUAL_CHUNK_PROMPT.format(
                document_text=document_text,
                chunk_content=chunk_content,
            )
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            # 兼容不同 LLM 封装：有的暴露 .text，有的只有 .content
            ctx = (
                resp.text
                if hasattr(resp, "text") and not callable(resp.text)
                else str(resp.content)
            ).strip()
            return ctx
        except Exception as e:
            # 单 chunk 失败不中断整条流水线：返回空串，调用方保留原文
            print(f"   [warning] 上下文生成失败，保留原始 chunk：{e}")
            return ""


async def add_context(
    chunks: list[Document],
    docs: list[Document],
    concurrency: int = MAX_CONTEXT_CONCURRENCY,
) -> list[Document]:
    """
    Contextual RAG：并发为所有 chunk 生成上下文，并拼接到 page_content 前方。

    功能点：
      1. 拼接原始文档全文，截断至 8000 字，避免撑爆模型 context
      2. 创建 QA 场景 LLM（temperature=0，描述更稳定）
      3. asyncio.gather + Semaphore 并发调用 generate_chunk_context
      4. 成功时改写为：`{上下文描述}\\n\\n{原始 chunk}`，再参与后续嵌入
         → 向量同时编码「在哪里」和「说了什么」
      5. 失败的 chunk 保持原文不变；打印增强成功比例

    Args:
        chunks:      split_documents 的输出（会被就地修改 page_content）
        docs:        load_document 的原始文档，用于拼全文参考
        concurrency: 最大并发 LLM 请求数

    Returns:
        同一 list[Document] 引用（page_content 可能已增强）
    """
    # todo 1.截断全文，避免超出模型上下文窗口（也控制 token 成本）
    full_doc_text = "\n\n".join(d.page_content for d in docs)[:8000]
    # todo 2.实例化LLM
    # temperature=0：定位描述应稳定可复现，不宜随机发挥
    llm = get_llm("qa", temperature=0)
    semaphore = asyncio.Semaphore(concurrency)

    # todo 3.并发发起所有 chunk 的上下文生成；Semaphore 在内部限流
    contexts = await asyncio.gather(*[
        generate_chunk_context(llm, full_doc_text, c.page_content, semaphore)
        for c in chunks
    ])

    # 就地改写：描述在前、原文在后，嵌入时两者一起进向量
    enriched = 0
    for chunk, ctx in zip(chunks, contexts):
        if ctx:
            chunk.page_content = f"{ctx}\n\n{chunk.page_content}"
            enriched += 1

    print(f"  上下文增强完成：{enriched}/{len(chunks)} 个 chunk 已添加描述")
    return chunks

def write_to_milvus(doc_chunks: list[DocumentChunk]) -> None:
    """
    将嵌入后的 DocumentChunk 批量写入 Milvus knowledge_domain。

    功能点：
      1. 空列表直接跳过并提示
      2. 通过 KnowledgeBaseClient 建立/复用 Milvus 连接
      3. upsert_chunks：主键存在则更新，不存在则插入（幂等写入）
      4. 打印写入条数与目标 Collection 名

    Args:
        doc_chunks: embed_chunks 的返回值
    """
    if not doc_chunks:
        print("  ⚠️  无 chunk 可写入，跳过")
        return

    kb = KnowledgeBaseClient()
    # upsert：同 id 覆盖旧向量，适合「改文档后重建」；不会产生重复主键
    written = kb.upsert_chunks(doc_chunks)
    print(f"  ✅ 写入完成：{written} 个 chunk → knowledge_domain")


async def build_pipeline(
    file_path: str,
    course_id: str,
    document_id: str,
    tenant_id: str = "tenant_default",
    version: str = "1.0",
    use_context: bool = True,
) -> None:
    """
    知识库建库完整流水线（编排入口）。

    功能点：
      Step 1    load_document：按类型加载 PDF / Markdown
      Step 2    split_documents：智能分块并写入 source_name
      Step 2.5  add_context：Contextual RAG（use_context=False 可跳过，省 API）
      Step 3    embed_chunks：BGE-M3 dense + sparse 双向量嵌入
      Step 4    write_to_milvus：upsert 到 knowledge_domain
      结束时打印 document_id，提醒更新同一文档时务必复用该 ID

    Args:
        file_path:   源文件路径
        course_id:   课程 UUID
        document_id: 文档 UUID（新建可随机；更新必须复用上次 ID）
        tenant_id:   租户 ID，默认 tenant_default
        version:     版本号，默认 1.0
        use_context: 是否启用 Contextual RAG
    """
    print(f"\n{'=' * 55}")
    print(" EduAgent 知识库构建")
    print(f" 文件      ：{file_path}")
    print(f" 课程      ：{course_id}")
    print(f" 文档 ID   ：{document_id}")
    print(f" 租户      ：{tenant_id}")
    print(f" Contextual RAG：{'启用' if use_context else '跳过（--no-context）'}")
    print(f"{'=' * 55}\n")

    # TODO Step 1：读取 → list[Document]（PDF 多页 / MD 整篇）
    print("📖 Step 1/4  读取文档…")
    docs = load_document(file_path)

    # TODO Step 2：分块 → 带 source_name 的 list[Document]
    print("\n✂️  Step 2/4  智能分块…")
    chunks = split_documents(docs, file_path)

    # TODO Step 2.5：Contextual RAG（优化点）
    # 关掉可省 LLM 费用、加快调试；正式入库建议开启以提升检索质量
    if use_context and chunks:
        print(
            f"\n🧠 Step 2.5  Contextual RAG 上下文增强"
            f"（并发={MAX_CONTEXT_CONCURRENCY}）…"
        )
        chunks = await add_context(chunks, docs)

    # TODO Step 3：嵌入 → list[DocumentChunk]（含 dense/sparse 与业务字段）
    print("\n🔢 Step 3/4  BGE-M3 嵌入…")
    doc_chunks = embed_chunks(
        chunks,
        course_id=course_id,
        document_id=document_id,
        tenant_id=tenant_id,
        version=version,
    )

    # TODO Step 4：写入 Milvus（upsert，幂等）
    print("\n💾 Step 4/4  写入 Milvus…")
    write_to_milvus(doc_chunks)

    print(f"\n🎉 完成！共处理 {len(doc_chunks)} 个 chunk")
    print(f"   document_id = {document_id}")
    # 关键提醒：换新 ID 再跑一遍会留下旧向量，无法被同路径自动覆盖
    print("   ⚠️  更新此文档时请保留此 document_id")


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 本地手动跑通入口：改下面常量即可，无需命令行参数。
    # ------------------------------------------------------------------
    # 基于本脚本位置解析项目根目录下的样例文件绝对路径
    FILE_PATH = Path(__file__).resolve().parents[1] / "samples" / "sample2.md"
    COURSE_ID = "3e76aeed-5e01-4aa7-be8d-2055d12b9ea7"  # 替换为实际课程 UUID
    DOCUMENT_ID = None  # None=自动生成；更新同一文档时填入上次输出的 ID
    TENANT_ID = "tenant_default"
    VERSION = "1.0"
    USE_CONTEXT = True  # False=跳过 Contextual RAG（快速调试，不耗 API）

    # 新建文档：随机 UUID；更新文档：必须用上次打印的 document_id
    doc_id = DOCUMENT_ID or str(uuid.uuid4())
    asyncio.run(build_pipeline(
        file_path=str(FILE_PATH),
        course_id=COURSE_ID,
        document_id=doc_id,
        tenant_id=TENANT_ID,
        version=VERSION,
        use_context=USE_CONTEXT,
    ))
