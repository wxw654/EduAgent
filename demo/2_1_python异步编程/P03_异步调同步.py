'''
需求：实现异步调用同步
1.实现异步调用同步
1.1 定义一个同步函数
1.2 定义一个异步函数
1.3 在异步函数里调用同步函数
1.3.1 获取当前的事件循环
1.3.2 将同步函数放入线程池执行
'''
import asyncio
import time

# TODO 1.实现异步调用同步
# todo 1.1 定义一个同步函数
def fetch(_post,_seconds): # 模型后端的接口
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    time.sleep(_seconds)
    print(f"处理前端请求：{_post}")
    time.sleep(_seconds)
    return "success"
# todo 1.2 定义一个异步函数
async def async_fetch(_post,_seconds): # async 关键字声明，定义携程函数
    '''
    _post:模拟前端的请求
    _seconds:模拟后端的耗时业务逻辑
    '''
    # todo 1.3 在异步函数里调用同步函数
    # 1.3.1 获取当前的事件循环
    loop = asyncio.get_event_loop()
    # 1.3.2 将同步函数放入线程池执行
    # None:默认线程池
    # fetch：同步方法名
    # _post,_seconds...,同步函数的参数
    result = await loop.run_in_executor(None, fetch, _post, _seconds)
    print(f"异步调用同步返回值：{result}")
if __name__ == '__main__':
    asyncio.run(async_fetch(_post="A",_seconds=1))