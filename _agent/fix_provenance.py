"""修正 config.json 里被 shell 编码弄乱的中文来源说明（只用文件内容，不走命令行参数）。"""
import json
from pathlib import Path

p = Path('/root/autodl-tmp/work/pkg_v4/config.json')
c = json.loads(p.read_text(encoding='utf-8'))
c['provenance']['source'] = '双视角 v11-dual-s43（0.8）+ v7-seed44 192（0.1）+ v10-seed44 224（0.1）'
c['provenance']['note'] = ('原始图像端到端 75.54%（352/466），macro F1 71.34；参数量 69,210,568；'
                          '已启用 IR 亮度兜底裁剪（仅作用于 YOLO 检测不到人的样本）')
c['provenance']['members'] = ['v11-dual-s43', 'v7-seed44', 'v10-seed44']
c['provenance']['weights'] = [0.8, 0.1, 0.1]
p.write_text(json.dumps(c, indent=4, ensure_ascii=False), encoding='utf-8')
print(p.read_text(encoding='utf-8')[-700:])
