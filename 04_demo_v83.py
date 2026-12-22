from workflow import execute
from demo import (
    setup,
    catalog,
    outfit,
    diagnosis,
    repair,
    explanation,
)


if __name__ == "__main__":
    execute([
        setup,  # 初始化展示環境
        catalog,  # 載入權重與商品目錄
        outfit,  # 處理穿搭圖片與文字
        diagnosis,  # 診斷不協調單品
        repair,  # 排序與替換候選
        explanation,  # 產生圖文說明
    ], demo=True)
