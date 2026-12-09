'''
需求：实现异步并发，对比同步比较耗时
1.实现异步并发
1.1 定义携程函数
1.2 使用asyncio.gather()，实现异步并发

2. 对比同步比较耗时
'''
import asyncio
import time
# TODO 1.实现异步并发
# todo 1.1 定义携程函数
async def async_fetch(_post,_seconds): # async 关键字声明，定义携程函数
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    await asyncio.sleep(_seconds)
    print(f"处理前端请求：{_post}")
# todo 1.2 使用asyncio.gather()，实现异步并发
async def main():
    await asyncio.gather(async_fetch(_post="A",_seconds=1),async_fetch(_post="B",_seconds=3),async_fetch(_post="C",_seconds=5))
# TODO 2.对比同步比较耗时
def fetch(_post,_seconds): # 模型后端的接口
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    time.sleep(_seconds)
    print(f"处理前端请求：{_post}")

if __name__ == '__main__':
    # TODO 1.测试异步并发的耗时
    # _start = time.time()
    # asyncio.run(main())
    # _end = time.time()
    # print(f"异步并发耗时：{_end-_start}")

    # TODO 2.测试同步的耗时
    _start = time.time()
    fetch(_post="A",_seconds=1)
    fetch(_post="B", _seconds=3)
    fetch(_post="C", _seconds=5)
    _end = time.time()
    print(f"同步并发耗时：{_end - _start}")