function CM = ConfusionMatrix(PredictY, TrueY)
% 计算混淆矩阵及评估指标，输入标签应为1和0或自动转换为-1（原0）

    % 转换0为-1以适配二分类标签
    PredictY = double(PredictY);
    TrueY = double(TrueY);
    PredictY(PredictY == 0) = -1;
    TrueY(TrueY == 0) = -1;

    % 计算混淆矩阵的基本元素
    TP = sum((PredictY == 1) & (TrueY == 1));
    TN = sum((PredictY == -1) & (TrueY == -1));
    FP = sum((PredictY == 1) & (TrueY == -1));
    FN = sum((PredictY == -1) & (TrueY == 1));

    % 样本总数及各类别数量
    m = numel(TrueY);
    P = sum(TrueY == 1);   % 真实正类数
    N = sum(TrueY == -1);  % 真实负类数

    % 计算评估指标
    Accuracy = (TP + TN) / m * 100;
    ErrorRate = (FP + FN) / m * 100;
    Sensitivity = TP / P * 100;
    Specificity = TN / N * 100;
    Precision = TP / (TP + FP) * 100;
    GMean = sqrt(Sensitivity * Specificity);
    FMeasure = 2 * (Precision * Sensitivity) / (Precision + Sensitivity);

    % 构建输出结构体
    CM = struct(...
        'ConfusionMatrix', [TP, FN; FP, TN],... % 标准混淆矩阵布局
        'Accuracy', Accuracy,...
        'ErrorRate', ErrorRate,...
        'Sensitivity', Sensitivity,...
        'Specificity', Specificity,...
        'Precision', Precision,...
        'GMean', GMean,...
        'FMeasure', FMeasure);

end