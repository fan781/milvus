import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import hashlib
from pathlib import Path
import json
import random

class ImageSearchSystem:
    def __init__(self, host="localhost", port=19530, collection_name="flower_images"):
        """
        初始化图像搜索系统
        :param host: Milvus服务器地址
        :param port: Milvus服务器端口
        :param collection_name: 集合名称
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.vector_dim = 512  # CLIP模型输出的特征维度
        self.feature_extractor = self._load_clip_model()
        self.collection = None
        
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
    
    def connect_to_milvus(self):
        """连接到Milvus数据库"""
        try:
            connections.connect(host=self.host, port=self.port)
            print(f"成功连接到Milvus数据库 ({self.host}:{self.port})")
            
            # 检查集合是否存在
            if utility.has_collection(self.collection_name):
                self.collection = Collection(self.collection_name)
                print(f"集合 {self.collection_name} 已存在")
                # 加载集合以准备搜索
                self.collection.load()
            else:
                print(f"集合 {self.collection_name} 不存在")
            
            return True
        except Exception as e:
            print(f"连接Milvus失败: {e}")
            return False

    def extract_image_features(self, image_path):
        """
        使用CLIP模型提取图像特征
        :param image_path: 图像路径
        :return: 特征向量
        """
        if self.feature_extractor is None:
            print("错误: CLIP模型未加载")
            return None
        
        try:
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

    def text_to_image_search(self, text_query, top_k=5):
        """
        以文搜图功能 - 将文本进行CLIP编码，然后向量搜索相似图片
        :param text_query: 文本查询
        :param top_k: 返回最相似的前K个结果
        :return: 相似图像列表
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return []
        
        try:
            import clip
            import torch
            
            self.collection.load()
            
            # 使用CLIP模型将文本转换为向量
            device = "cuda" if torch.cuda.is_available() else "cpu"
            text_input = clip.tokenize([text_query]).to(device)
            
            with torch.no_grad():
                text_features = self.feature_extractor.encode_text(text_input)
                # 归一化特征向量
                text_features /= text_features.norm(dim=-1, keepdim=True)
                # 转换为numpy数组
                query_vector = text_features.cpu().numpy().flatten().astype(np.float32)
            
            # 搜索相似图像 - 使用image_vector字段
            search_params = {
                "metric_type": "COSINE",  # 使用余弦相似度
                "params": {"nprobe": 10}
            }
            
            results = self.collection.search(
                data=[query_vector],
                anns_field="image_vector",  # 使用image_vector字段进行搜索
                param=search_params,
                limit=top_k,
                output_fields=["id", "image_path", "image_class", "minio_url"]  # 包含URL
            )
            
            similar_images = []
            for hits in results:
                for hit in hits:
                    similar_images.append({
                        "id": hit.entity.get("id"),
                        "path": hit.entity.get("image_path"),
                        "class": hit.entity.get("image_class"),
                        "minio_url": hit.entity.get("minio_url"),  # 包含minio_url
                        "distance": hit.distance
                    })
            
            print(f"找到与 '{text_query}' 相关的 {len(similar_images)} 张图片")
            return similar_images
        except Exception as e:
            print(f"文本搜索时出错: {e}")
            return []

    def get_random_images(self, top_k=20):
        """
        获取随机图片用于首页展示
        :param top_k: 返回图片数量
        :return: 随机图片列表
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return []
        
        try:
            # 加载集合
            self.collection.load()
            
            # 获取所有实体总数
            total_count = self.collection.num_entities
            
            # 如果数据不足请求的数量，则获取全部
            if total_count < top_k:
                top_k = total_count
            
            if top_k <= 0:
                return []
            
            # 为了实现随机查询，我们可以使用offset参数配合随机偏移
            import random
            # 计算起始位置的随机偏移
            max_offset = max(0, total_count - top_k)
            start_offset = random.randint(0, max_offset) if max_offset > 0 else 0
            
            # 使用query方法获取指定范围的数据
            results = self.collection.query(
                expr="0 <= id < 9999999",  # 假设ID范围在这个范围内
                output_fields=["id", "image_path", "image_class", "minio_url", "image_caption", "text_vector"],
                offset=start_offset,
                limit=top_k
            )
            
            random_images = []
            for item in results:
                random_images.append({
                    "id": item.get("id"),
                    "class": item.get("image_class"),
                    "minio_url": item.get("minio_url"),
                    "distance": 0.0  # 随机图片距离设为0
                })
            
            # 打乱结果顺序以增加随机性
            random.shuffle(random_images)
            
            print(f"随机获取了 {len(random_images)} 张图片 (从{total_count}张中选取)")
            return random_images
        except Exception as e:
            print(f"随机获取图片时出错: {e}")
            # 如果上述方法失败，尝试另一种方式获取前N条记录并打乱
            try:
                results = self.collection.query(
                    expr="0 <= id < 9999999",
                    output_fields=["id", "image_path", "image_class", "minio_url", "image_caption"],
                    limit=top_k
                )
                
                random_images = []
                for item in results:
                    random_images.append({
                        "id": item.get("id"),
                        "class": item.get("image_class"),
                        "minio_url": item.get("minio_url"),
                        "distance": 0.0
                    })
                
                random.shuffle(random_images)
                return random_images
            except Exception as e2:
                print(f"备用方法也失败: {e2}")
                return []


    def search_similar_images(self, image_path, top_k=5):
        """
        根据图像搜索相似图像（以图搜图）
        :param image_path: 查询图像路径
        :param top_k: 返回最相似的前K个结果
        :return: 相似图像列表
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return []
        
        self.collection.load()
        
        # 提取查询图像特征
        query_vector = self.extract_image_features(image_path)
        if query_vector is None:
            return []
        
        # 搜索相似图像 - 使用image_vector字段
        search_params = {
            "metric_type": "COSINE",  # 使用余弦相似度
            "params": {"nprobe": 10}
        }
        
        results = self.collection.search(
            data=[query_vector],
            anns_field="image_vector",  # 使用image_vector字段进行搜索
            param=search_params,
            limit=top_k,
            output_fields=["id", "image_path", "image_class", "minio_url"]  # 包含URL
        )
        
        similar_images = []
        for hits in results:
            for hit in hits:
                similar_images.append({
                    "id": hit.entity.get("id"),
                    "path": hit.entity.get("image_path"),
                    "class": hit.entity.get("image_class"),
                    "minio_url": hit.entity.get("minio_url"),  # 包含minio_url
                    "distance": hit.distance
                })
        
        print(f"找到与 {os.path.basename(image_path)} 最相似的 {len(similar_images)} 张图片")
        return similar_images


def interactive_menu():
    """交互式菜单函数 - 只包含以图搜图和以文搜图功能"""
    # 初始化图像搜索系统
    search_system = ImageSearchSystem()
    
    # 连接Milvus
    if not search_system.connect_to_milvus():
        print("无法连接到Milvus，请确保Milvus服务正在运行")
        return
    
    if search_system.collection is None:
        print("集合不存在或无法连接")
        return
    
    while True:
        print("\n" + "="*50)
        print("图像搜索系统")
        print("="*50)
        print("请选择操作:")
        print("1. 以图搜图")
        print("2. 以文搜图")
        print("3. 退出系统")
        print("-"*50)
        
        try:
            choice = input("请输入选项 (1-3): ").strip()
            
            if choice == "1":
                # 以图搜图
                print("\n--- 以图搜图 ---")
                image_path = input("请输入查询图片路径 (例如: D:/桌面/人工智能/程序/向量数据库/data/flower_photos/rose/image.jpg): ").strip()
                if os.path.exists(image_path):
                    try:
                        top_k = int(input("请输入返回结果数量 (默认5): ") or "5")
                        results = search_system.search_similar_images(image_path, top_k)
                        
                        if results:
                            print(f"\n与 {os.path.basename(image_path)} 最相似的 {len(results)} 张图片:")
                            for i, img in enumerate(results):
                                print(f"  {i+1}. {os.path.basename(img['path'])}")
                                print(f"     ID: {img['id']}, 类别: {img['class']}, 距离: {img['distance']:.4f}, URL: {img['minio_url']}")
                        else:
                            print("未找到相似图片")
                    except ValueError:
                        print("请输入有效的数字!")
                else:
                    print("图片路径不存在!")
            
            elif choice == "2":
                # 以文搜图
                print("\n--- 以文搜图 ---")
                text_query = input("请输入描述 (例如: '红色玫瑰', '黄色向日葵'): ").strip()
                if text_query:
                    try:
                        top_k = int(input("请输入返回结果数量 (默认5): ") or "5")
                        results = search_system.text_to_image_search(text_query, top_k)
                        
                        if results:
                            print(f"\n与 '{text_query}' 相关的 {len(results)} 张图片:")
                            for i, img in enumerate(results):
                                print(f"  {i+1}. {os.path.basename(img['path'])}")
                                print(f"     ID: {img['id']}, 类别: {img['class']}, 距离: {img['distance']:.4f}, URL: {img['minio_url']}")
                        else:
                            print("未找到相关图片")
                    except ValueError:
                        print("请输入有效的数字!")
                else:
                    print("文本描述不能为空!")
            
            elif choice == "3":
                # 退出系统
                print("感谢使用图像搜索系统!")
                break
            
            else:
                print("无效选项，请输入1-3之间的数字!")
        
        except KeyboardInterrupt:
            print("\n\n程序被用户中断")
            break
        except Exception as e:
            print(f"发生错误: {e}")


if __name__ == "__main__":
    interactive_menu()