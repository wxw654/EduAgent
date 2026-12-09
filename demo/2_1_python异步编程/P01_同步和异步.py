'''
需求：实现同步和异步
1.实现同步函数
2.实现异步函数
'''
import time
import asyncio
# TODO 1.实现同步函数
def fetch(_post,_seconds): # 模型后端的接口
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    time.sleep(_seconds)
    print(f"处理前端请求：{_post}")
    time.sleep(_seconds)
# TODO 2.实现异步函数
async def async_fetch(_post,_seconds): # async 关键字声明，定义携程函数
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    await asyncio.sleep(_seconds)
    print(f"处理前端请求：{_post}")

if __name__ == '__main__':
    _start = time.time()
    # fetch(_post="A",_seconds=2)
    asyncio.run(async_fetch(_post="B",_seconds=1))
    _end = time.time()
    print(f"同步耗时：{_end-_start}")