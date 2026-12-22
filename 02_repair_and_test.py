from workflow import execute
from evaluation import (
    candidates,
    ranking,
    recovery,
    cases,
    test_setup,
    inference,
    diagnosis,
    test_candidates,
    scoring,
    metrics,
    bootstrap,
    report,
)


if __name__ == "__main__":
    execute([
        candidates,  # 建立驗證集候選
        ranking,  # 重新編碼與排序
        recovery,  # 評估原單品找回率
        cases,  # 準備說明案例
        test_setup,  # 固定測試設定
        inference,  # 測試集推論
        diagnosis,  # 計算診斷指標
        test_candidates,  # 建立測試集候選
        scoring,  # 計算候選分數
        metrics,  # 評估Oracle與端到端修復
        bootstrap,  # 配對Bootstrap
        report,  # 彙整正式結果
    ], demo=False)
