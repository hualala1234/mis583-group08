from workflow import execute
from training import (
    clean_data,
    images,
    misfits,
    flip,
    features,
    baseline,
    relations,
    single_stage,
    predictions,
    errors,
    ablation,
    search,
    extension,
    curves,
    validation,
    thresholds,
    selection,
)


if __name__ == "__main__":
    execute([
        clean_data,  # 清理切分與洩漏資料
        images,  # 下載圖片與整理快取
        misfits,  # 建立與檢查MISFITs
        flip,  # 訓練FLIP
        features,  # 擷取與合併特徵
        baseline,  # 訓練參考模型M0
        relations,  # 建立配對與關係模型
        single_stage,  # 訓練M0與PL單階段模型
        predictions,  # 驗證集推論
        errors,  # 門檻與錯誤分析
        ablation,  # 訓練P與PA並比較消融結果
        search,  # Optuna搜尋
        extension,  # 延長訓練T7與T9
        curves,  # 比較訓練曲線
        validation,  # 驗證最佳與最終權重
        thresholds,  # 選擇MID門檻
        selection,  # 配對Bootstrap與最終選模
    ], demo=False)
