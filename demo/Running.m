clear; clc; close all; diary 'Diary.txt'; ttic = tic;warning('off', 'all');
%% ============================== Ⅰ. 运行设置 ==============================
% 1. 基础参数
Para.AutoRec = "ON";
Para.time = datestr(now, 30);
S = 1;

% 2. 模型选择
ModS = ["MVLUSI_bestall"];
% 3. 核参数设置
Para.vmatrix = 'Vmatrix';
Para.CDFx = 'uniform';
Para.v_ker = 'theta_ker';
Para.kpar.ktype = 'rbf';  % poly/lin/rbf
pa = struct('min',-8, 'step',2, 'max',8, 'taomin',0.1, 'taostep',0.4, 'taomax',0.9);

% 4. 数据集选择
datasets = dir(fullfile("./DataforTest", '*.mat'));
name = datasets;

% 5. 实验设置
Repeat = length(S);
k = 3;

%% ============================== Ⅱ. 主运行流程 ==============================
for data_idx = 1:length(datasets)
    Para.name = datasets(data_idx).name;
    fprintf('%s\n%s Dataset: %s\n%s\n', repmat('=',1,50), datestr(now),  Para.name, repmat('=',1,50));
    folder = "./DataforTest/" +  Para.name;
    load(folder);
        views = {'XA', 'XB'}; 
    X = [];
    dims = zeros(1, length(views)); 
    for v = 1:length(views)
        view_name = views{v};
        task_1.(view_name) = mapminmax(task_1.(view_name)', 0, 1)';
        X = [X, task_1.(view_name)]; 
        dims(v) = size(task_1.(view_name), 2); 
    end

    for mod_idx = 1:length(ModS)
        Mod = ModS(mod_idx);      MAC = zeros(1,1);  
        for chongfu = 1:Repeat

                seed = S(chongfu);
            
            rng(seed);
            [X_train, Y_train, X_test, Y_test] = TT(X, task_1.y, 0.6);
            Data = struct();
            
            start_idx = 1;
            for v = 1:length(views)
                end_idx = start_idx + dims(v) - 1;
                Data.(['X_train_' views{v}(end)]) = X_train(:, start_idx:end_idx);
                Data.(['X_test_' views{v}(end)]) = X_test(:, start_idx:end_idx);
                start_idx = end_idx + 1;
            end
            Data.Y_train = Y_train;
            Data.Y_test = Y_test;
                    Para.eps = 0.001;
                    Res = MVLUSI_F_bestall(Data, k, pa, Para);
            result = struct('Mod',Mod, 'seed',seed, 'chongfu',chongfu);
            result = catstruct(result, Res);
            ResultsInfo(result, Para);

            MAC(chongfu) = result.ac_test;
        end
        fprintf('Model: %s ',  Mod);
        fprintf('AC=%.2f\n', mean(MAC));
    end
end
fprintf('%s\nTotal Time: %.2f seconds\n%s\n', repmat('=',1,50), toc(ttic), repmat('=',1,50));
diary off;