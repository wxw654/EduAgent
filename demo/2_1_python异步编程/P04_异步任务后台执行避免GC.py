'''
需求：实现异步任务后台执行，防止GC
1.定义一个异步函数
2.把异步函数放到后台执行
3.定义一个全局变量set(),将后台的异步函数对象存入数组（给后台任务增加强引用）
4.后台执行完毕之后，解除后台任务的强引用，让GC进行回收，避免内存占用
'''
import asyncio
import time
_background_task:set[asyncio.Task] =set() #定义一个全局变量set(),
#TODO 1.定义一个异步函数
async def async_fetch(_post,_seconds): # async 关键字声明，定义携程函数
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    await asyncio.sleep(_seconds)
    print(f"处理前端请求：{_post}")

async def main():
    # TODO 2.把异步函数放到后台执行
    task =asyncio.create_task(async_fetch(_post="A",_seconds=1))
    #TODO 3.将后台的异步函数对象存入数组（给后台任务增加强引用）
    _background_task.add(task)
    #TODO 4.后台执行完毕之后，解除后台任务的强引用，让GC进行回收，避免内存占用
    task.add_done_callback(_background_task.discard)
    await asyncio.sleep(3)

if __name__ == '__main__':
    asyncio.run(main())