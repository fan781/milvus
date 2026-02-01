import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import hashlib
from pathlib import Path
import json

class MilvusImageVectorizer:
    def __init__(self, host="192.192.34.162", port=19530):
        """
        初始化Milvus连接
        :param host: Milvus服务器地址
        :param port: Milvus服务器端口
        """
        self.host = host
        self.port = port
        self.collection_name = "flower_images"
        self.vector_dim = 512  # CLIP模型输出的特征维度
        self.feature_extractor = self._load_clip_model()
        
    def _load_clip_model(self):
        """加载CLIP模型用于特征提取"""
        try:
            import clip
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, preprocess = clip.load("ViT-B/32", device=device)
            model.eval()
            self.clip_preprocess = preprocess
            self.device = device
            return model
        except ImportError:
            print("警告: 未安装clip库，特征提取功能将受限")
            return None
    
    def connect(self):
        """连接到Milvus数据库"""
        try:
            connections.connect(host=self.host, port=self.port)
            print(f"成功连接到Milvus数据库 ({self.host}:{self.port})")
            return True
        except Exception as e:
            print(f"连接Milvus失败: {e}")
            return False
    
    def create_collection(self):
        """创建集合用于存储图像向量"""
        # 检查集合是否已存在
        if utility.has_collection(self.collection_name):
            print(f"集合 {self.collection_name} 已存在，删除旧集合...")
            collection = Collection(self.collection_name)
            collection.drop()
        
        # 定义集合的schema，新增minio_url和image_vector字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="image_class", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="minio_url", dtype=DataType.VARCHAR, max_length=500),  # 新增字段：MinIO URL
            FieldSchema(name="image_vector", dtype=DataType.FLOAT_VECTOR, dim=self.vector_dim),  # 新增字段：CLIP图像向量
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.vector_dim)  # 保留原向量字段（可选）
        ]
        
        schema = CollectionSchema(fields, description="花卉图像向量数据库 - 包含MinIO URL和CLIP图像向量")
        
        # 创建集合
        collection = Collection(name=self.collection_name, schema=schema)
        print(f"集合 {self.collection_name} 创建成功")
        
        # 删除旧索引并为所有向量字段创建索引
        try:
            if collection.has_index(field_name="image_vector"):
                collection.drop_index(field_name="image_vector")
            if collection.has_index(field_name="vector"):
                collection.drop_index(field_name="vector")
        except:
            pass  # 如果索引不存在，则忽略错误
        
        # 为image_vector字段创建索引
        image_vector_index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "COSINE",  # 使用余弦相似度更适合CLIP向量
            "params": {"nlist": 100}
        }
        collection.create_index(field_name="image_vector", index_params=image_vector_index_params)
        print("image_vector索引创建成功")
        
        # 为vector字段创建索引（如果保留的话）
        vector_index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 100}
        }
        collection.create_index(field_name="vector", index_params=vector_index_params)
        print("vector索引创建成功")
        
        return collection
    
    def extract_image_features(self, image_path):
        """
        使用CLIP模型提取图像特征向量
        :param image_path: 图像路径
        :return: 特征向量
        """
        try:
            if self.feature_extractor is None:
                # 如果没有CLIP，返回随机向量作为演示
                print(f"警告: 无法加载CLIP模型，为 {image_path} 生成随机向量")
                return np.random.rand(self.vector_dim).astype(np.float32)
            
            # 加载并预处理图像
            image = Image.open(image_path).convert('RGB')
            
            # 使用CLIP预处理
            image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
            
            # 提取特征
            with torch.no_grad():
                image_features = self.feature_extractor.encode_image(image_input)
                # 归一化特征向量
                image_features /= image_features.norm(dim=-1, keepdim=True)
                # 转换为numpy数组
                vector = image_features.cpu().numpy().flatten()
                
            return vector.astype(np.float32)
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            # 返回随机向量作为备选方案
            return np.random.rand(self.vector_dim).astype(np.float32)
    
    def load_images_from_folder(self, folder_path):
        """
        从文件夹加载所有图像
        :param folder_path: 文件夹路径
        :return: 图像路径列表和类别列表
        """
        image_paths = []
        image_classes = []
        
        # 支持的图像格式
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(supported_formats):
                    image_path = os.path.join(root, file)
                    # 从路径中提取类别名（子文件夹名）
                    class_name = os.path.basename(os.path.dirname(image_path))
                    image_paths.append(image_path)
                    image_classes.append(class_name)
                    
        print(f"找到 {len(image_paths)} 张图像")
        return image_paths, image_classes
    
    def insert_images_to_milvus(self, folder_path):
        """
        将文件夹中的图像插入Milvus数据库，使用minio_image_mapping.json中的映射关系
        :param folder_path: 图像文件夹路径
        """
        # 获取集合
        collection = Collection(self.collection_name)
        collection.load()  # 加载集合到内存
        
        # 加载minio_image_mapping.json文件
        mapping_file = "minio_image_mapping.json"
        if not os.path.exists(mapping_file):
            print(f"错误: 找不到 {mapping_file} 文件")
            return
        
        with open(mapping_file, 'r', encoding='utf-8') as f:
            minio_mapping = json.load(f)
        
        print(f"加载了 {len(minio_mapping)} 个图像映射关系")
        
        # 加载图像
        image_paths, image_classes = self.load_images_from_folder(folder_path)
        
        # 批量插入数据
        batch_size = 10  # 每批处理10张图片以避免内存问题
        total_processed = 0
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_classes = image_classes[i:i+batch_size]
            
            vectors = []
            minio_urls = []
            valid_paths = []
            valid_classes = []
            image_vectors = []  # CLIP图像向量
            
            # 提取特征向量并查找对应的minio URL
            for img_path, img_class in zip(batch_paths, batch_classes):
                vector = self.extract_image_features(img_path)
                
                # 查找对应的minio URL - 处理可能的路径分隔符差异
                # 尝试多种路径格式以确保匹配
                minio_url = (
                    minio_mapping.get(img_path) or 
                    minio_mapping.get(img_path.replace('/', '\\')) or 
                    minio_mapping.get(img_path.replace('\\', '/')) or 
                    ""
                )
                
                if vector is not None and len(vector) == self.vector_dim:
                    vectors.append(vector)
                    image_vectors.append(vector)  # 使用相同的向量，也可以单独处理
                    valid_paths.append(img_path)
                    valid_classes.append(img_class)
                    minio_urls.append(minio_url)
                else:
                    print(f"跳过无效图像: {img_path}")
            
            if vectors:
                # 插入数据到Milvus - 按照 "minio_url + image_vector + 元数据" 结构
                entities = [
                    valid_paths,      # image_path
                    valid_classes,    # image_class
                    minio_urls,       # minio_url
                    image_vectors,    # image_vector
                    vectors           # vector (保留原向量)
                ]
                
                insert_result = collection.insert(entities)
                print(f"已插入 {len(vectors)} 张图像，共处理 {total_processed + len(vectors)}/{len(image_paths)} 张")
                total_processed += len(vectors)
        
        print(f"总共插入 {total_processed} 张图像到Milvus数据库")
        
        # 构建索引
        collection.flush()
        print("数据刷新完成")
        
    def search_similar_images(self, image_path, top_k=5):
        """
        根据图像搜索相似图像
        :param image_path: 查询图像路径
        :param top_k: 返回最相似的前K个结果
        :return: 相似图像列表
        """
        collection = Collection(self.collection_name)
        collection.load()
        
        # 提取查询图像特征
        query_vector = self.extract_image_features(image_path)
        if query_vector is None:
            return []
        
        # 搜索相似图像 - 使用新的image_vector字段
        search_params = {
            "metric_type": "COSINE",  # 使用与索引相同的度量类型
            "params": {"nprobe": 10}
        }
        
        results = collection.search(
            data=[query_vector],
            anns_field="image_vector",  # 使用新的image_vector字段
            param=search_params,
            limit=top_k,
            output_fields=["image_path", "image_class", "minio_url"]  # 包含minio_url
        )
        
        similar_images = []
        for hits in results:
            for hit in hits:
                similar_images.append({
                    "path": hit.entity.get("image_path"),
                    "class": hit.entity.get("image_class"),
                    "minio_url": hit.entity.get("minio_url"),  # 包含minio_url
                    "distance": hit.distance
                })
        
        return similar_images

def main():
    # 初始化向量化器
    vectorizer = MilvusImageVectorizer()
    
    # 连接Milvus
    if not vectorizer.connect():
        print("无法连接到Milvus，请确保Milvus服务正在运行")
        return
    
    # 创建集合
    vectorizer.create_collection()
    
    # 指定flower_photos文件夹路径
    flower_photos_path = "D:/桌面/人工智能/程序/vector_database/data/flower_photos"
    
    if not os.path.exists(flower_photos_path):
        print(f"错误: 找不到 {flower_photos_path} 文件夹")
        return
    
    # 将图像插入Milvus
    print("开始将图像插入Milvus数据库...")
    vectorizer.insert_images_to_milvus(flower_photos_path)
    
    print("图像插入完成!")

if __name__ == "__main__":
    main()