import json

# 1. 打开你上传的 names.txt 文件
with open('names.txt', 'r', encoding='utf-8') as f:
    # 逐行读取，并使用 strip() 去除每一行开头和结尾的空格或换行符
    # 过滤掉可能的空行
    names = [line.strip() for line in f.readlines() if line.strip()]

# 2. 将列表转换为带有索引的字典
# 枚举每一项，将索引 i（转为字符串）作为键，中文名字作为值
# Torchvision 的默认索引是从 0 开始的，所以我们这里也从 0 开始映射
cat_to_name = {str(i): name for i, name in enumerate(names)}

# 3. 将字典保存为 JSON 文件
# ensure_ascii=False 非常重要，它能确保中文字符在文件中正常显示，而不是变成反斜杠开头的 Unicode 编码
with open('cat_to_name.json', 'w', encoding='utf-8') as f:
    json.dump(cat_to_name, f, ensure_ascii=False, indent=4)

print(f"🎉 转换完成！成功读取了 {len(cat_to_name)} 个花卉类别，已生成 cat_to_name.json")