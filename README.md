# Milvus 向量数据库 - 图像相似度搜索系统

一个利用 Milvus 向量数据库和 CLIP 神经网络模型进行语义图像理解的高级图像相似度搜索系统。该系统与 MinIO 集成用于图像资产的分布式存储，并提供图像到图像和文本到图像的搜索功能。

## 功能特性

- **基于向量的图像搜索**: 利用 CLIP 模型将图像转换为高维向量进行语义相似度比较
- **文本到图像搜索**: 支持使用自然语言查询搜索图像
- **图像到图像搜索**: 查找与查询图像在视觉和语义上相似的图像
- **分布式存储**: 与 MinIO 集成实现可扩展的图像存储
- **完整的 CRUD 操作**: 完整的创建、读取、更新、删除图像记录功能
- **交互式命令行界面**: 用户友好的命令行界面用于管理和搜索图像

## 架构

系统由三个主要组件组成：

1. **Milvus 向量数据库**: 存储图像特征向量，支持高性能相似度搜索
2. **MinIO 对象存储**: 用于存储原始图像文件的分布式存储
3. **CLIP 模型集成**: 将图像和文本转换为语义向量

### 数据模式

Milvus 集合包含以下字段：
- `id`: 自动生成的主键
- `image_path`: 图像文件的本地路径
- `image_class`: 图像的类别/分类
- `minio_url`: MinIO 中存储图像的 URL 引用
- `image_vector`: 512 维的 CLIP 特征向量

## 基础设施设置

系统使用 Docker Compose 编排三个服务：

- **Etcd**: 用于 Milvus 元数据的分布式键值存储
- **MinIO**: 图像文件的对象存储服务
- **Milvus Standalone**: 向量数据库服务

### 端口
- Milvus API: 19530
- Milvus 指标: 9091
- MinIO API: 9000
- MinIO 控制台: 9001

## 安装与设置

### 前置条件
- Docker 和 Docker Compose
- Python 3.7+
- PyTorch
- OpenAI CLIP 库
- pymilvus 库

### 1. 启动基础设施服务

```bash
docker-compose up -d
```

### 2. 安装依赖

```bash
pip install torch torchvision torchaudio
pip install git+https://github.com/openai/CLIP.git
pip install pymilvus
pip install minio
pip install pillow
pip install numpy
```

### 3. 上传图像到 MinIO

首先，将图像上传到 MinIO 存储：

```bash
python upload_to_minio.py
```

这将创建一个 `minio_image_mapping.json` 文件，映射本地路径到 MinIO URL。

### 4. 初始化系统

```bash
# 用于基本向量化和插入
python connection.py

# 用于完整 CRUD 操作
python image_crud.py

# 用于搜索功能
python image_search.py
```

## 使用方法

### 图像 CRUD 操作

运行交互式 CRUD 系统：

```bash
python image_crud.py
```

功能：
- 添加单张或批量图像
- 按 ID 或类别查询
- 按 ID 或类别更新图像信息
- 按 ID 或类别删除图像
- 获取图像总数

### 图像搜索

运行交互式搜索系统：

```bash
python image_search.py
```

功能：
- 图像到图像搜索（查找相似图像）
- 文本到图像搜索（使用自然语言搜索）
- 随机图像浏览

### 编程方式使用

#### 初始化系统：
```python
from image_crud import ImageCRUD

crud_system = ImageCRUD(host="localhost", port=19530)
crud_system.connect_to_milvus()
```

#### 添加图像：
```python
success = crud_system.add_image(
    image_path="/path/to/image.jpg",
    image_class="rose",
    minio_url="http://minio:9000/bucket/image.jpg"
)
```

#### 搜索相似图像：
```python
similar_images = crud_system.search_similar_images("/path/to/query_image.jpg", top_k=5)
```

## 配置

### 环境变量

创建一个 `.env` 文件来配置 MinIO 凭据：

```env
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
```

### 连接参数

默认连接设置：
- Milvus 主机: localhost
- Milvus 端口: 19530
- 集合名称: flower_images
- MinIO 存储桶: flower

这些可以在初始化类时自定义。

## 项目结构

```
milvus/
├── connection.py          # 核心向量化和 Milvus 连接
├── image_crud.py          # 完整 CRUD 操作及交互式菜单
├── image_search.py        # 搜索功能（文本和图像搜索）
├── upload_to_minio.py     # 上传图像到 MinIO 的工具
├── docker-compose.yml     # 基础设施编排
├── minio_image_mapping.json  # 本地路径到 MinIO URL 映射
└── note.md               # 开发笔记
```

## 技术细节

### 向量化过程

1. 图像通过 OpenAI 的 CLIP 视觉变换器（ViT-B/32）处理
2. 特征向量被归一化为单位长度
3. 向量存储为 Milvus 中的 512 维 FLOAT_VECTOR 字段
4. 使用 COSINE 度量进行相似度计算

### 索引策略

- 使用 IVF_FLAT 索引算法进行快速近似最近邻搜索
- COSINE 距离度量针对归一化的 CLIP 嵌入进行了优化
- nlist 参数设置为 100，平衡性能和准确性

## 故障排除

### 常见问题

1. **连接失败**: 确保所有 Docker 服务都在运行（`docker-compose ps`）
2. **CLIP 模型加载**: 验证 PyTorch 安装和模型下载的网络连接
3. **内存问题**: 分批处理图像以避免 GPU/CPU 内存耗尽
4. **MinIO 访问**: 检查凭据和到 MinIO 服务的网络连接

### 性能提示

- 根据可用内存调整批次大小
- 微调 nprobe 参数以平衡搜索速度和准确性
- 在批量操作期间监控资源使用情况

## 贡献

1. Fork 此仓库
2. 创建功能分支
3. 进行修改
4. 提交拉取请求

## 许可证

此项目在 MIT 许可证条款下作为开源软件提供。