import os
from minio import Minio
from minio.error import S3Error
import json
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

def upload_images_to_minio():
    # MINIO配置 - 尝试可能的端口组合
    # 根据web信息，控制台在7131端口，API端口可能不同
    possible_endpoints = [
        "192.9.0.18:7130",    # 可能的API端口
    ]
    
    bucket_name = "flower"
    
    # 从环境变量获取认证信息，如果未设置则使用默认值
    access_key = os.getenv('MINIO_ACCESS_KEY', 'minioadmin')
    secret_key = os.getenv('MINIO_SECRET_KEY', '%qEQhAHT9s')
    
    client = None
    connected = False
    
    # 尝试多个端口直到连接成功
    for endpoint in possible_endpoints:
        try:
            print(f"尝试连接到MINIO服务器: {endpoint}")
            client = Minio(
                endpoint,
                access_key=access_key,
                secret_key=secret_key,
                secure=False  # 因为是HTTP而不是HTTPS
            )
            
            # 尝试列出存储桶来测试连接
            buckets = client.list_buckets()
            print(f"成功连接到MINIO服务器: {endpoint}")
            connected = True
            minio_endpoint = endpoint  # 保存成功的端点
            break
        except Exception as err:
            print(f"无法连接到MINIO服务器 {endpoint}: {err}")
            continue
    
    if not connected:
        print("无法连接到任何MINIO服务器端点")
        return
    
    # 检查桶是否存在，如果不存在则创建
    try:
        if not client.bucket_exists(bucket_name):
            client.make_bucket(bucket_name)
            print(f"桶 {bucket_name} 已创建")
        else:
            print(f"桶 {bucket_name} 已存在")
    except S3Error as err:
        print(f"操作桶时出错: {err}")
        return
    
    # 图片文件夹路径
    folder_path = r"D:\桌面\人工智能\程序\vector_database\data\flower_photos"
    
    # 存储映射关系
    url_mapping = {}
    
    # 遍历文件夹中的所有图片
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            # 检查是否为图片文件
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp')):
                local_file_path = os.path.join(root, file)
                
                # 上传到MINIO，只使用文件名作为对象名（不保留子目录结构）
                object_name = file  # 只使用文件名
                
                try:
                    # 上传文件
                    client.fput_object(
                        bucket_name, 
                        object_name, 
                        local_file_path,
                        content_type="image/jpeg"  # 对于图像文件，可以设置适当的MIME类型
                    )
                    
                    # 生成访问URL - 符合用户要求的格式
                    image_url = f"http://{minio_endpoint}/{bucket_name}/{object_name}"
                    
                    # 记录映射关系
                    url_mapping[local_file_path] = image_url
                    
                    print(f"成功上传: {local_file_path} -> {image_url}")
                    
                except S3Error as err:
                    print(f"上传失败 {local_file_path}: {err}")
    
    # 将映射关系保存到JSON文件
    mapping_file = "minio_image_mapping.json"
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(url_mapping, f, ensure_ascii=False, indent=2)
    
    print(f"\n映射关系已保存到 {mapping_file}")
    print(f"总共上传了 {len(url_mapping)} 张图片")
    
    return url_mapping

if __name__ == "__main__":
    upload_images_to_minio()