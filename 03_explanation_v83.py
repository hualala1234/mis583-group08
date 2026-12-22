from workflow import execute
from explanation import (
    setup,
    attributes,
    generation,
    ablation,
    reliability,
)


if __name__ == "__main__":
    execute([
        setup,  # 載入案例與Qwen
        attributes,  # 抽取視覺屬性
        generation,  # 建立提示與生成開發集說明
        ablation,  # 比較E0至E3
        reliability,  # 分析生成可靠度
    ], demo=False)
