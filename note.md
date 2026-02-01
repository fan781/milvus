# milvus 
```
docker run -d
```


# attu
```js
docker run -p 3000:3000 -e MILVUS_URL=192.192.34.162:19530 zilliz/attu:v2.6
```

## 集合
- 必须把集合加载到内存中才能进行索引
- 生命周期：创建 - 加载 - 释放 - 未加载状态