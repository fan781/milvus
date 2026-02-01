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
from minio import Minio
from minio.error import S3Error
from dotenv import load_dotenv


class ImageCRUD:
    def __init__(self, host="localhost", port=19530, collection_name="flower_images"):
        """
        初始化图像CRUD系统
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
        # 初始化MinIO客户端
        self.minio_client = None
        self.minio_bucket = "flower"
        self.mapping_file = "minio_image_mapping.json"
        self._setup_minio_client()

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

    def _setup_minio_client(self):
        """设置MinIO客户端连接"""
        try:
            # 加载环境变量
            load_dotenv()
            
            # MINIO配置
            possible_endpoints = [
                "192.9.0.18:7130",    # 可能的API端口
            ]
            
            # 从环境变量获取认证信息，如果未设置则使用默认值
            access_key = os.getenv('MINIO_ACCESS_KEY', 'minioadmin')
            secret_key = os.getenv('MINIO_SECRET_KEY', '%qEQhAHT9s')
            
            connected = False
            
            # 尝试多个端口直到连接成功
            for endpoint in possible_endpoints:
                try:
                    print(f"尝试连接到MINIO服务器: {endpoint}")
                    self.minio_client = Minio(
                        endpoint,
                        access_key=access_key,
                        secret_key=secret_key,
                        secure=False  # 因为是HTTP而不是HTTPS
                    )
                    
                    # 尝试列出存储桶来测试连接
                    buckets = self.minio_client.list_buckets()
                    print(f"成功连接到MINIO服务器: {endpoint}")
                    connected = True
                    self.minio_endpoint = endpoint  # 保存成功的端点
                    break
                except Exception as err:
                    print(f"无法连接到MINIO服务器 {endpoint}: {err}")
                    continue
            
            if not connected:
                print("警告: 无法连接到任何MINIO服务器端点")
                return False
            
            # 检查桶是否存在，如果不存在则创建
            try:
                if not self.minio_client.bucket_exists(self.minio_bucket):
                    self.minio_client.make_bucket(self.minio_bucket)
                    print(f"桶 {self.minio_bucket} 已创建")
                else:
                    print(f"桶 {self.minio_bucket} 已存在")
            except S3Error as err:
                print(f"操作桶时出错: {err}")
                return False
            
            return True
            
        except Exception as e:
            print(f"设置MinIO客户端时出错: {e}")
            return False

    def _upload_to_minio(self, local_file_path):
        """上传文件到MinIO并更新映射文件"""
        if self.minio_client is None:
            print("错误: MinIO客户端未初始化")
            return None
        
        try:
            # 获取文件名
            file_name = os.path.basename(local_file_path)
            
            # 上传文件到MinIO
            self.minio_client.fput_object(
                self.minio_bucket, 
                file_name, 
                local_file_path,
                content_type="image/jpeg"  # 对于图像文件，设置适当的MIME类型
            )
            
            # 生成访问URL
            image_url = f"http://{self.minio_endpoint}/{self.minio_bucket}/{file_name}"
            
            # 更新映射文件
            self._update_mapping_file(local_file_path, image_url)
            
            print(f"成功上传: {local_file_path} -> {image_url}")
            return image_url
            
        except S3Error as err:
            print(f"上传到MinIO失败 {local_file_path}: {err}")
            return None
        except Exception as e:
            print(f"上传到MinIO时发生错误: {e}")
            return None

    def _remove_from_minio(self, local_file_path):
        """从MinIO删除文件并更新映射文件"""
        if self.minio_client is None:
            print("错误: MinIO客户端未初始化")
            return False
        
        try:
            # 获取文件名
            file_name = os.path.basename(local_file_path)
            
            # 从MinIO删除文件
            self.minio_client.remove_object(self.minio_bucket, file_name)
            
            # 从映射文件中移除条目
            self._remove_from_mapping_file(local_file_path)
            
            print(f"成功从MinIO删除: {local_file_path}")
            return True
            
        except S3Error as err:
            print(f"从MinIO删除失败 {local_file_path}: {err}")
            return False
        except Exception as e:
            print(f"从MinIO删除时发生错误: {e}")
            return False

    def _update_mapping_file(self, local_file_path, minio_url):
        """更新映射文件"""
        try:
            # 读取现有映射
            if os.path.exists(self.mapping_file):
                with open(self.mapping_file, 'r', encoding='utf-8') as f:
                    mapping = json.load(f)
            else:
                mapping = {}
            
            # 更新映射
            mapping[local_file_path] = minio_url
            
            # 写回文件
            with open(self.mapping_file, 'w', encoding='utf-8') as f:
                json.dump(mapping, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"更新映射文件时出错: {e}")

    def _remove_from_mapping_file(self, local_file_path):
        """从映射文件中移除条目"""
        try:
            # 读取现有映射
            if os.path.exists(self.mapping_file):
                with open(self.mapping_file, 'r', encoding='utf-8') as f:
                    mapping = json.load(f)
            else:
                mapping = {}
            
            # 移除条目
            if local_file_path in mapping:
                del mapping[local_file_path]
            
            # 写回文件
            with open(self.mapping_file, 'w', encoding='utf-8') as f:
                json.dump(mapping, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"更新映射文件时出错: {e}")

    def connect_to_milvus(self):
        """连接到Milvus数据库"""
        try:
            connections.connect(host=self.host, port=self.port)
            print(f"成功连接到Milvus数据库 ({self.host}:{self.port})")

            # 检查集合是否存在
            if utility.has_collection(self.collection_name):
                self.collection = Collection(self.collection_name)
                print(f"集合 {self.collection_name} 已存在")
                # 加载集合以准备操作
                self.collection.load()
            else:
                print(f"集合 {self.collection_name} 不存在")
                # 创建新集合
                self.create_collection()

            return True
        except Exception as e:
            print(f"连接Milvus失败: {e}")
            return False

    def create_collection(self):
        """创建集合用于存储图像向量"""
        # 检查集合是否已存在
        if utility.has_collection(self.collection_name):
            print(f"集合 {self.collection_name} 已存在")
            return

        # 定义集合的schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="image_class", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="minio_url", dtype=DataType.VARCHAR, max_length=500),  # MinIO URL
            FieldSchema(name="image_vector", dtype=DataType.FLOAT_VECTOR, dim=self.vector_dim),  # CLIP图像向量
        ]

        schema = CollectionSchema(fields, description="花卉图像向量数据库 - 包含MinIO URL和CLIP图像向量")

        # 创建集合
        collection = Collection(name=self.collection_name, schema=schema)
        print(f"集合 {self.collection_name} 创建成功")

        # 为image_vector字段创建索引
        image_vector_index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "COSINE",  # 使用余弦相似度更适合CLIP向量
            "params": {"nlist": 100}
        }
        collection.create_index(field_name="image_vector", index_params=image_vector_index_params)
        print("image_vector索引创建成功")

        self.collection = collection
        return collection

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

    def add_image(self, image_path, image_class=None, minio_url=None):
        """
        添加图像到数据库
        :param image_path: 图像路径
        :param image_class: 图像类别
        :param minio_url: MinIO存储URL
        :return: 插入结果
        """
        if not os.path.exists(image_path):
            print(f"错误: 图像路径 {image_path} 不存在")
            return False

        if self.collection is None:
            print("错误: 集合未初始化")
            return False

        try:
            # 如果没有提供minio_url，则上传到MinIO
            if minio_url is None:
                minio_url = self._upload_to_minio(image_path)
                if minio_url is None:
                    print(f"错误: 上传到MinIO失败，无法添加图像 {image_path}")
                    return False
            else:
                # 如果提供了minio_url，仍需更新映射文件
                self._update_mapping_file(image_path, minio_url)

            # 提取图像特征
            image_vector = self.extract_image_features(image_path)
            if image_vector is None:
                print("错误: 无法提取图像特征")
                # 清理：如果上传到MinIO成功但在后续步骤失败，删除已上传的文件
                if minio_url.startswith('http'):
                    self._remove_from_minio(image_path)
                return False

            # 准备插入数据 - 需要提供所有非自动生成的字段
            entities = [
                [image_path],  # image_path
                [image_class or ""],  # image_class
                [minio_url],  # minio_url
                [image_vector.tolist()],  # image_vector
                [image_vector.tolist()]   # vector (重复使用image_vector，也可以使用不同的向量)
            ]

            # 插入数据
            insert_result = self.collection.insert(entities)
            print(f"成功添加图像 {os.path.basename(image_path)}, IDs: {len(insert_result.primary_keys)}")

            # 刷新集合以使更改生效
            self.collection.flush()

            return True
        except Exception as e:
            print(f"添加图像时出错: {e}")
            return False

    def add_images_batch(self, image_list):
        """
        批量添加图像到数据库
        :param image_list: 图像信息列表，每个元素为字典，包含image_path, image_class, minio_url
        :return: 插入结果
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return False

        if not image_list:
            print("错误: 图像列表为空")
            return False

        try:
            # 准备批量插入的数据
            image_paths = []
            image_classes = []
            minio_urls = []
            image_vectors = []

            for img_info in image_list:
                image_path = img_info.get('image_path')
                image_class = img_info.get('image_class', '')
                minio_url = img_info.get('minio_url', '')

                if not os.path.exists(image_path):
                    print(f"警告: 图像路径 {image_path} 不存在，跳过")
                    continue

                # 如果没有提供minio_url，则上传到MinIO
                if not minio_url:
                    minio_url = self._upload_to_minio(image_path)
                    if minio_url is None:
                        print(f"警告: 上传 {image_path} 到MinIO失败，跳过")
                        continue
                else:
                    # 如果提供了minio_url，仍需更新映射文件
                    self._update_mapping_file(image_path, minio_url)

                # 提取图像特征
                image_vector = self.extract_image_features(image_path)
                if image_vector is None:
                    print(f"警告: 无法提取图像 {image_path} 的特征，跳过")
                    # 清理：如果上传到MinIO成功但在后续步骤失败，删除已上传的文件
                    if minio_url.startswith('http'):
                        self._remove_from_minio(image_path)
                    continue

                image_paths.append(image_path)
                image_classes.append(image_class)
                minio_urls.append(minio_url)
                image_vectors.append(image_vector.tolist())

            if not image_paths:
                print("没有有效的图像可以添加")
                return False

            # 准备插入数据 - 需要提供所有非自动生成的字段
            entities = [
                image_paths,           # image_path
                image_classes,         # image_class
                minio_urls,            # minio_url
                image_vectors,         # image_vector
                image_vectors          # vector (重复使用image_vector)
            ]

            # 批量插入数据
            insert_result = self.collection.insert(entities)
            print(f"成功批量添加 {len(insert_result.primary_keys)} 张图像")

            # 刷新集合以使更改生效
            self.collection.flush()

            return True
        except Exception as e:
            print(f"批量添加图像时出错: {e}")
            return False

    def query_image_by_id(self, image_id):
        """
        根据ID查询图像
        :param image_id: 图像ID
        :return: 图像信息
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return None

        try:
            # 加载集合
            self.collection.load()

            # 查询指定ID的图像
            result = self.collection.query(
                expr=f"id == {image_id}",
                output_fields=["id", "image_path", "image_class", "minio_url"]
            )

            if result:
                img_data = result[0]
                return {
                    "id": img_data.get("id"),
                    "image_path": img_data.get("image_path"),
                    "image_class": img_data.get("image_class"),
                    "minio_url": img_data.get("minio_url")
                }
            else:
                print(f"未找到ID为 {image_id} 的图像")
                return None
        except Exception as e:
            print(f"查询图像时出错: {e}")
            return None

    def query_images_by_class(self, image_class, limit=10):
        """
        根据类别查询图像
        :param image_class: 图像类别
        :param limit: 返回结果数量限制
        :return: 图像列表
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return []

        try:
            # 加载集合
            self.collection.load()

            # 查询指定类别的图像
            result = self.collection.query(
                expr=f'image_class like "%{image_class}%"',
                output_fields=["id", "image_path", "image_class", "minio_url"],
                limit=limit
            )

            images = []
            for img_data in result:
                images.append({
                    "id": img_data.get("id"),
                    "image_path": img_data.get("image_path"),
                    "image_class": img_data.get("image_class"),
                    "minio_url": img_data.get("minio_url")
                })

            print(f"找到 {len(images)} 张类别为 '{image_class}' 的图像")
            return images
        except Exception as e:
            print(f"按类别查询图像时出错: {e}")
            return []

    def query_all_images(self, limit=100):
        """
        查询所有图像
        :param limit: 返回结果数量限制
        :return: 图像列表
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return []

        try:
            # 加载集合
            self.collection.load()

            # 查询所有图像
            result = self.collection.query(
                expr="0 <= id < 9999999",  # 假设ID范围在这个范围内
                output_fields=["id", "image_path", "image_class", "minio_url"],
                limit=limit
            )

            images = []
            for img_data in result:
                images.append({
                    "id": img_data.get("id"),
                    "image_path": img_data.get("image_path"),
                    "image_class": img_data.get("image_class"),
                    "minio_url": img_data.get("minio_url")
                })

            print(f"查询到 {len(images)} 张图像")
            return images
        except Exception as e:
            print(f"查询所有图像时出错: {e}")
            return []

    def update_image(self, image_id, image_path=None, image_class=None, minio_url=None):
        """
        更新图像信息
        :param image_id: 图像ID
        :param image_path: 新的图像路径
        :param image_class: 新的图像类别
        :param minio_url: 新的MinIO URL
        :return: 更新结果
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return False

        try:
            # 首先查询当前图像信息
            current_img = self.query_image_by_id(image_id)
            if not current_img:
                print(f"未找到ID为 {image_id} 的图像")
                return False

            # 准备更新后的值
            new_image_path = image_path if image_path is not None else current_img['image_path']
            new_image_class = image_class if image_class is not None else current_img['image_class']
            new_minio_url = minio_url if minio_url is not None else current_img['minio_url']

            # 如果图像路径被更新，需要重新提取特征并处理MinIO文件
            if image_path and image_path != current_img['image_path']:
                if not os.path.exists(image_path):
                    print(f"错误: 图像路径 {image_path} 不存在")
                    return False
                
                image_vector = self.extract_image_features(image_path)
                if image_vector is None:
                    print("错误: 无法提取新图像的特征")
                    return False

                # 删除旧记录（会自动从MinIO删除旧文件）
                self.delete_image_by_id(image_id)
                
                # 添加新的图像记录（会自动上传到MinIO）
                return self.add_image(new_image_path, new_image_class, new_minio_url)
            else:
                # 只更新非向量字段，这里我们删除旧记录再添加新记录，因为Milvus对更新有限制
                image_vector = self.extract_image_features(current_img['image_path'])
                if image_vector is None:
                    print("错误: 无法提取图像特征")
                    return False

                # 删除旧记录（会自动从MinIO删除旧文件）
                self.delete_image_by_id(image_id)
                
                # 添加更新后的图像记录（如果图像路径未改变，minio_url会保持不变）
                return self.add_image(new_image_path, new_image_class, new_minio_url)
        except Exception as e:
            print(f"更新图像时出错: {e}")
            return False

    def delete_image_by_id(self, image_id):
        """
        根据ID删除图像
        :param image_id: 图像ID
        :return: 删除结果
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return False

        try:
            # 首先查询要删除的图像信息，以便从MinIO中也删除它
            image_info = self.query_image_by_id(image_id)
            if not image_info:
                print(f"未找到ID为 {image_id} 的图像")
                return False

            # 删除指定ID的图像
            delete_result = self.collection.delete(f"id == {image_id}")
            print(f"成功删除ID为 {image_id} 的图像，删除计数: {delete_result.delete_count}")

            # 从MinIO中删除对应的图像文件
            image_path = image_info['image_path']
            self._remove_from_minio(image_path)

            # 刷新集合以使更改生效
            self.collection.flush()

            return True
        except Exception as e:
            print(f"删除图像时出错: {e}")
            return False

    def delete_images_by_class(self, image_class):
        """
        根据类别删除图像
        :param image_class: 图像类别
        :return: 删除结果
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return False

        try:
            # 先查询该类别的所有图像信息（不只是ID）
            result = self.collection.query(
                expr=f'image_class like "%{image_class}%"',
                output_fields=["id", "image_path"]
            )

            if not result:
                print(f"未找到类别为 '{image_class}' 的图像")
                return False

            # 收集所有要删除的ID和图像路径
            ids_to_delete = [item["id"] for item in result]
            image_paths_to_delete = [item["image_path"] for item in result]
            ids_str = ", ".join(str(id) for id in ids_to_delete)

            # 删除这些图像
            delete_result = self.collection.delete(f"id in [{ids_str}]")
            print(f"成功删除 {delete_result.delete_count} 张类别为 '{image_class}' 的图像")

            # 从MinIO中删除对应的图像文件
            for image_path in image_paths_to_delete:
                self._remove_from_minio(image_path)

            # 刷新集合以使更改生效
            self.collection.flush()

            return True
        except Exception as e:
            print(f"按类别删除图像时出错: {e}")
            return False

    def get_total_count(self):
        """
        获取图像总数
        :return: 图像总数
        """
        if self.collection is None:
            print("错误: 集合未初始化")
            return 0

        try:
            # 加载集合
            self.collection.load()
            count = self.collection.num_entities
            print(f"数据库中共有 {count} 张图像")
            return count
        except Exception as e:
            print(f"获取图像总数时出错: {e}")
            return 0


def interactive_menu():
    """交互式菜单函数 - 实现图像CRUD操作"""
    # 初始化图像CRUD系统
    crud_system = ImageCRUD()

    # 连接Milvus
    if not crud_system.connect_to_milvus():
        print("无法连接到Milvus，请确保Milvus服务正在运行")
        return

    if crud_system.collection is None:
        print("集合不存在或无法连接")
        return

    while True:
        print("\n" + "="*60)
        print("                  图像管理系统")
        print("="*60)
        print("功能菜单:")
        print("[增] 1. 新增单张图片")
        print("     2. 批量新增图片")
        print("[查] 3. 根据ID查询图片")
        print("     4. 根据类别查询图片")
        print("     5. 查询所有图片")
        print("     6. 获取图片总数")
        print("[改] 7. 修改图片信息")
        print("[删] 8. 删除指定图片(根据ID)")
        print("     9. 删除一类图片(根据类别)")
        print("     0. 退出系统")
        print("-"*60)
        
        try:
            choice = input("请输入功能编号 (0-9): ").strip()

            if choice == "1":
                # 添加单张图像
                print("\n--- 添加单张图像 ---")
                image_path = input("请输入图像路径: ").strip()
                image_class = input("请输入图像类别 (可选): ").strip() or None
                minio_url = input("请输入MinIO URL (可选): ").strip() or None
                
                if os.path.exists(image_path):
                    success = crud_system.add_image(image_path, image_class, minio_url)
                    if success:
                        print("图像添加成功!")
                    else:
                        print("图像添加失败!")
                else:
                    print("图像路径不存在!")

            elif choice == "2":
                # 批量添加图像
                print("\n--- 批量添加图像 ---")
                print("请按照格式输入图像信息，每行一个图像，格式为: 图像路径|类别|MinIO_URL")
                print("示例: D:/image1.jpg|玫瑰|http://minio.example.com/image1.jpg")
                print("输入 'done' 结束输入:")
                
                image_list = []
                while True:
                    line = input().strip()
                    if line.lower() == 'done':
                        break
                    
                    parts = line.split('|')
                    if len(parts) >= 1:
                        img_info = {
                            'image_path': parts[0].strip(),
                            'image_class': parts[1].strip() if len(parts) > 1 else '',
                            'minio_url': parts[2].strip() if len(parts) > 2 else ''
                        }
                        image_list.append(img_info)
                
                if image_list:
                    success = crud_system.add_images_batch(image_list)
                    if success:
                        print(f"批量添加 {len(image_list)} 张图像成功!")
                    else:
                        print("批量添加图像失败!")
                else:
                    print("没有输入任何图像信息")

            elif choice == "3":
                # 根据ID查询图像
                print("\n--- 根据ID查询图像 ---")
                try:
                    image_id = int(input("请输入图像ID: "))
                    result = crud_system.query_image_by_id(image_id)
                    if result:
                        print(f"图像信息:")
                        print(f"  ID: {result['id']}")
                        print(f"  路径: {result['image_path']}")
                        print(f"  类别: {result['image_class']}")
                        print(f"  MinIO URL: {result['minio_url']}")
                    else:
                        print("未找到指定ID的图像")
                except ValueError:
                    print("请输入有效的数字ID!")

            elif choice == "4":
                # 根据类别查询图像
                print("\n--- 根据类别查询图像 ---")
                image_class = input("请输入图像类别: ").strip()
                try:
                    limit = int(input("请输入返回结果数量 (默认10): ") or "10")
                    results = crud_system.query_images_by_class(image_class, limit)
                    
                    if results:
                        print(f"找到 {len(results)} 张相关图像:")
                        for i, img in enumerate(results):
                            print(f"  {i+1}. ID: {img['id']}, 类别: {img['image_class']}")
                            print(f"     路径: {img['image_path']}")
                            print(f"     URL: {img['minio_url']}")
                    else:
                        print("未找到相关图像")
                except ValueError:
                    print("请输入有效的数字!")

            elif choice == "5":
                # 查询所有图像
                print("\n--- 查询所有图像 ---")
                try:
                    limit = int(input("请输入返回结果数量 (默认100): ") or "100")
                    results = crud_system.query_all_images(limit)
                    
                    if results:
                        print(f"找到 {len(results)} 张图像:")
                        for i, img in enumerate(results):
                            print(f"  {i+1}. ID: {img['id']}, 类别: {img['image_class']}")
                            print(f"     路径: {img['image_path']}")
                            print(f"     URL: {img['minio_url']}")
                    else:
                        print("数据库中没有图像")
                except ValueError:
                    print("请输入有效的数字!")

            elif choice == "6":
                # 获取图像总数
                print("\n--- 获取图像总数 ---")
                count = crud_system.get_total_count()
                print(f"数据库中共有 {count} 张图像")

            elif choice == "7":
                # 更新图像信息
                print("\n--- 更新图像信息 ---")
                try:
                    image_id = int(input("请输入要更新的图像ID: "))
                    
                    print("以下为可选更新项，直接回车表示不更新:")
                    new_path = input("新图像路径 (可选): ").strip() or None
                    new_class = input("新图像类别 (可选): ").strip() or None
                    new_url = input("新MinIO URL (可选): ").strip() or None
                    
                    success = crud_system.update_image(image_id, new_path, new_class, new_url)
                    if success:
                        print("图像更新成功!")
                    else:
                        print("图像更新失败!")
                except ValueError:
                    print("请输入有效的数字ID!")

            elif choice == "8":
                # 删除图像(根据ID)
                print("\n--- 删除图像(根据ID) ---")
                try:
                    image_id = int(input("请输入要删除的图像ID: "))
                    confirm = input(f"确认删除ID为 {image_id} 的图像吗? (y/N): ").strip().lower()
                    if confirm == 'y':
                        success = crud_system.delete_image_by_id(image_id)
                        if success:
                            print("图像删除成功!")
                        else:
                            print("图像删除失败!")
                    else:
                        print("取消删除操作")
                except ValueError:
                    print("请输入有效的数字ID!")

            elif choice == "9":
                # 删除图像(根据类别)
                print("\n--- 删除图像(根据类别) ---")
                image_class = input("请输入要删除的图像类别: ").strip()
                confirm = input(f"确认删除类别为 '{image_class}' 的所有图像吗? (y/N): ").strip().lower()
                if confirm == 'y':
                    success = crud_system.delete_images_by_class(image_class)
                    if success:
                        print("图像删除成功!")
                    else:
                        print("图像删除失败!")
                else:
                    print("取消删除操作")

            elif choice == "9":
                # 获取图像总数
                print("\n--- 获取图像总数 ---")
                count = crud_system.get_total_count()
                print(f"数据库中共有 {count} 张图像")

            elif choice == "0":
                # 退出系统
                print("感谢使用图像管理系统!")
                break

            else:
                print("无效选项，请输入1-10之间的数字!")

        except KeyboardInterrupt:
            print("\n\n程序被用户中断")
            break
        except Exception as e:
            print(f"发生错误: {e}")


if __name__ == "__main__":
    interactive_menu()