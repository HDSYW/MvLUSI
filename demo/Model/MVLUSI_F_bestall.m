function result=MVLUSI_F_bestall(Data,k,pa,Para)
X_train_A=Data.X_train_A;X_train_B=Data.X_train_B;
Y_train=Data.Y_train;
X_test_A=Data.X_test_A;X_test_B=Data.X_test_B;
Y_test=Data.Y_test;
V_Matrix = 'Vmatrix';
Para.vmatrix = V_Matrix;CDFx = Para.CDFx;
test_ac2=0;test_ac1=0;test_ac=0;
Para.Miter=20;
% Para.kpar.ktype = ktype;
%% >>>>>>>>>>>>>>>>>>>> Setp 1 <<<<<<<<<<<<<<<<<<<<
indices1 = crossvalind('Kfold',X_train_A(:,1),k);
% fprintf('Step 1 %s\n',"*SVM-A* *SVM-B*")
% fprintf('%s\n', repmat('-', 1, 50));
for j = pa.min:pa.step:pa.max
    Para.p1 = 2.^j;
    for power=pa.min:pa.step:pa.max
        Para.kpar.kp1 =2.^power; Para.kpar.kp2 = 0;
        for i = 1:k
            test = (indices1 == i); train = ~test;
            Trn.X = X_train_A(train,:); Trn.Y = Y_train(train,:);
            X = X_train_A(test,:)  ;  Y = Y_train(test,:);
            % ---------- Model ----------
            [PY , ~] = LIB_L1SVC(X , Trn , Para);
            M_Acc(i) = sum(PY==Y)/length(Y)*100;
        end
        mean_Acc =mean(M_Acc);
        if  mean_Acc>test_ac1
            test_ac1=mean_Acc;best_p1=Para.p1;best_kp1=Para.kpar.kp1 ;
        end
    end
end
% -------------------- Test and prediction --------------------
Trn.X=X_train_A; Trn.Y=Y_train; Para.p1=best_p1; Para.kpar.kp1=best_kp1;
% ---------- P ----------
[PredictY_TA , model_trainA] = LIB_L1SVC(X_train_A , Trn , Para);
DVA=model_trainA.dv;
KPA.kp1=best_kp1;KPA.ktype=Para.kpar.ktype;

test_ac1=0;
indices2 = crossvalind('Kfold',X_train_B(:,1),k);
for j = pa.min:pa.step:pa.max
    Para.p1 = 2.^j;
    for power=pa.min:pa.step:pa.max
        Para.kpar.kp1 =2.^power; Para.kpar.kp2 = 0;
        for i = 1:k
            test = (indices2 == i); train = ~test;
            Trn.X = X_train_B(train,:); Trn.Y = Y_train(train,:);
            X = X_train_B(test,:)  ;  Y = Y_train(test,:);
            % ---------- Model ----------
            [PY , ~] = LIB_L1SVC(X , Trn , Para);
            M_Acc(i) = sum(PY==Y)/length(Y)*100;
        end
        mean_Acc =mean(M_Acc);
        if  mean_Acc>test_ac1
            test_ac1=mean_Acc;best_p1=Para.p1;best_kp1=Para.kpar.kp1 ;
        end
    end
end
% -------------------- Test and prediction --------------------
Trn.X=X_train_B; Trn.Y=Y_train; Para.p1=best_p1; Para.kpar.kp1=best_kp1;
% ---------- P ----------
[PredictY_TB , model_trainB] = LIB_L1SVC(X_train_B , Trn , Para);
DVB=model_trainB.dv;
KPB.kp1=best_kp1;KPB.ktype=Para.kpar.ktype;
% >>>>>>>>>>>>>>>>>>>> End <<<<<<<<<<<<<<<<<<<<

%% >>>>>>>>>>>>>>>>>>>> Setp 2 <<<<<<<<<<<<<<<<<<<<
BestPset=[];
SelectP=["PCA","A_Y","Kernel","DV","T_Y","one"];%PY+Kernel+SVM_DV+PCA-feature
% fprintf('Step 2 *MVLUSI* \n')
% fprintf('%s\n', repmat('-', 1, 50));
indices = crossvalind('Kfold',X_train_A(:,1),k);
for PPP=1:length(SelectP)
    Tp=SelectP(PPP);test_ac=0;
    for power = pa.min:pa.step:pa.max
        Para.kpar.kp1 =2.^power;
        Para.kpar.kp2 = 0;
        Para.v_sig = 2.^power;
        for j = pa.min:pa.step:pa.max
            Para.p1=2.^j;
            for tao= pa.taomin:pa.taostep:pa.taomax
                Para.p3=tao;
                for i = 1:k
                    test = (indices == i); train = ~test;
                    Trn.XA = X_train_A(train,:); Trn.XB = X_train_B(train,:); Trn.Y = Y_train(train,:);
                    ValX.A = X_train_A(test,:); ValX.B = X_train_B(test,:); ValY = Y_train(test,:);
                    % ---------- Vmatrix ----------
%                     [V_u,~] = Vmatrix(Trn.XA,CDFx,Para.v_sig,Para.v_ker); Para.V_u=V_u;
                    Para.V_u=eye(size(Trn.XA,1),size(Trn.XA,1));
                    [Para.P_u,Para.psi_u] = DPcaculate(Trn.XB, Trn.Y,X_train_B(train,:), PredictY_TB(train,:),Y_train, DVB(train,:), KPB, Tp);
%                     [V_v,~] = Vmatrix(Trn.XB,CDFx,Para.v_sig,Para.v_ker); Para.V_v=V_v;
                    Para.V_v=eye(size(Trn.XB,1),size(Trn.XB,1));
                    [Para.P_v,Para.psi_v] = DPcaculate(Trn.XA, Trn.Y,X_train_A(train,:), PredictY_TA(train,:),Y_train, DVA(train,:), KPA, Tp);
                    % ---------- Model ----------
                    [PredictY , model] = MVLUSI(ValX , Trn , Para);
                    % [PredictY , model] = CCPMVLUSI(ValX , Trn , Para);
                    M_Acc(i) = sum(PredictY.tst==ValY)/length(ValY)*100;
                end
                mean_Acc =mean(M_Acc);
                if  mean_Acc>test_ac
                    test_ac=mean_Acc;  best_model=model;
                    best_v_sig=Para.v_sig; best_kp1=Para.kpar.kp1; best_p1=Para.p1;best_p3=Para.p3;
                end
            end
        end
    end
    %     T_uv1=abs(ones(length(ValY),1)'*(best_model.Fu-best_model.Fv)+ones(length(ValY),1)'*(best_model.Fu-best_model.Fv))./max(best_model.Fu-best_model.Fv);
    %     T_uv2=0.5*abs(ValY'*(best_model.Fu-ValY))./max(best_model.Fu-ValY)+0.5*abs(ValY'*(best_model.Fv-ValY))./max(best_model.Fv-ValY);
    T_uv1=abs(ones(length(ValY),1)'*(best_model.Fu-best_model.Fv)+ones(length(ValY),1)'*(best_model.Fu-best_model.Fv));
    T_uv2=0.5*abs(ValY'*(best_model.Fu-ValY))+0.5*abs(ValY'*(best_model.Fv-ValY));
    T_uv(PPP)=(T_uv1+T_uv2)./2;
% % %     %     TTT=(sum(abs(best_model.Fu-ValY))+sum(abs(best_model.Fv-ValY)))/2;
%     TTT=sum(0.3*ones(length(ValY),1));
%     if T_uv(PPP)<TTT
%         BestPset=[BestPset,Tp];
%     end
    %     B_v(PPP)=best_v_sig; B_K(PPP)=best_kp1; B_p1(PPP)=best_p1;B_p3(PPP)=best_p3;
%     if PPP==1
%         fprintf('The T_criterion is %.2f\n',TTT)
%     end
%     fprintf('Complete %s T_uv=%.2f\n',SelectP(PPP),T_uv(PPP))
end
for PP=1:length(SelectP)
    TTT=median(T_uv);
    if T_uv(PP)<=TTT
        BestPset=[BestPset,SelectP(PP)];
    end
    %     B_v(PPP)=best_v_sig; B_K(PPP)=best_kp1; B_p1(PPP)=best_p1;B_p3(PPP)=best_p3;
%     if PP==1
%         fprintf('The T_criterion is %.2f\n',TTT)
%     end
%     fprintf('Complete %s T_uv=%.2f\n',SelectP(PP),T_uv(PP))
end
% fprintf('%s\n', repmat('-', 1, 50));
% mid=median(T_uv);
% pos=find(T_uv==mid);
% [m, pos]=min(T_uv);
% fprintf('The Best psi is %s\n',SelectP(pos))
% ---防止没有任何一个谓词符合条件---
if isempty(BestPset)
    %     [m, pos]=min(T_uv);
    %     BestPset=SelectP(pos);
    BestPset="Zero";
end
for power = pa.min:pa.step:pa.max
    Para.kpar.kp1 =2.^power;
    Para.kpar.kp2 = 0;
    Para.v_sig = 2.^power;
    for j = pa.min:pa.step:pa.max
        Para.p1=2.^j;
        for tao= pa.taomin:pa.taostep:pa.taomax
            Para.p3=tao;
            for i = 1:k
                test = (indices == i); train = ~test;
                Trn.XA = X_train_A(train,:); Trn.XB = X_train_B(train,:); Trn.Y = Y_train(train,:);
                ValX.A = X_train_A(test,:); ValX.B = X_train_B(test,:); ValY = Y_train(test,:);
                % ---------- Vmatrix ----------
%                 [V_u,~] = Vmatrix(Trn.XA,CDFx,Para.v_sig,Para.v_ker); Para.V_u=V_u;
                Para.V_u=eye(size(Trn.XA,1),size(Trn.XA,1));
                Para.P_u=zeros(length(Trn.Y),length(Trn.Y));
                for pu=1:length(BestPset)
                    [P_u,Para.psi_u] = DPcaculate(Trn.XB, Trn.Y,Trn.XB, Trn.Y,Y_train, DVB(train,:), KPB, BestPset(pu));
                    Para.P_u=Para.P_u+P_u;
                end
                Para.P_u=Para.P_u./length(BestPset);
%                 [V_v,~] = Vmatrix(Trn.XB,CDFx,Para.v_sig,Para.v_ker); Para.V_v=V_v;
                Para.V_v=eye(size(Trn.XB,1),size(Trn.XB,1));
                Para.P_v=zeros(length(Trn.Y),length(Trn.Y));
                for pv=1:length(BestPset)
                    [P_v,Para.psi_v] = DPcaculate(Trn.XA, Trn.Y,Trn.XA, Trn.Y,Y_train, DVA(train,:), KPA, BestPset(pv));
                    Para.P_v=Para.P_v+P_v;
                end
                Para.P_v=Para.P_v./length(BestPset);
                % ---------- Model ----------
                [PredictY , model] = MVLUSI(ValX , Trn , Para);
                % [PredictY , model] = CCPMVLUSI(ValX , Trn , Para);
                M_Acc(i) = sum(PredictY.tst==ValY)/length(ValY)*100;
            end
            mean_Acc =mean(M_Acc);
            if  mean_Acc>test_ac
                test_ac=mean_Acc;  best_model=model;
                best_v_sig=Para.v_sig; best_kp1=Para.kpar.kp1; best_p1=Para.p1;best_p3=Para.p3;
            end
        end
    end
%     fprintf('Complete %.2f %% \n',(power+8)./16*100)
end
% >>>>>>>>>>>>>>>>>>>> Test and prediction <<<<<<<<<<<<<<<<<<<<
Trn.XA = X_train_A; Trn.XB = X_train_B; Trn.Y = Y_train;
ValX.A = X_test_A; ValX.B = X_test_B; ValY = Y_test;
Para.v_sig=best_v_sig   ;    Para.kpar.kp1=best_kp1; Para.p1=best_p1;Para.p3=best_p3;
% ---------- u V & P matrix ----------
% [V_u,~] = Vmatrix(Trn.XA,CDFx,Para.v_sig,Para.v_ker); Para.V_u=V_u;
Para.V_u=eye(size(Trn.XA,1),size(Trn.XA,1));
% Para.V_u=Para.V_u./norm(Para.V_u,2);
Para.P_u=zeros(length(Trn.Y),length(Trn.Y));
for pu=1:length(BestPset)
    [P_u,Para.psi_u] = DPcaculate(Trn.XB, Trn.Y,X_train_B, PredictY_TB,Y_train, DVB, KPB, BestPset(pv));
    Para.P_u=Para.P_u+P_u;
end
Para.P_u=Para.P_u./length(BestPset);

% ---------- v V & P matrix ----------
% [V_v,~] = Vmatrix(Trn.XB,CDFx,Para.v_sig,Para.v_ker); Para.V_v=V_v;
Para.V_v=eye(size(Trn.XB,1),size(Trn.XB,1));
% Para.V_v=Para.V_v./norm(Para.V_v,2);
Para.P_v=zeros(length(Trn.Y),length(Trn.Y));
for pv=1:length(BestPset)
    [P_v,Para.psi_v] = DPcaculate(Trn.XA, Trn.Y,X_train_A, PredictY_TA,Y_train, DVA, KPA, BestPset(pv));
    Para.P_v=Para.P_v+P_v;
end
Para.P_v=Para.P_v./length(BestPset);
% ---------- Model ----------
% ttic=tic;
[PredictY , model] = MVLUSI(ValX , Trn , Para);
% [PredictY , model] = CCPMVLUSI(ValX , Trn , Para);
% toc(ttic)
PredictY.tst(PredictY.tst==-1)=0;
CM = ConfusionMatrix(PredictY.tst,ValY) ;
result.ac_test=CM.Accuracy;
result.F=CM.FMeasure; result.GM=CM.GMean;
result.p1=best_p1;result.p2=best_kp1;
result.p3=best_v_sig;result.p4=best_p3;
% fprintf('%s\n', repmat('-', 1, 50))        ; fprintf('Test_AC=%.2f||',result.ac_test); fprintf('Test_GM=%.2f||\n',result.GM);
% fprintf('BestC=%.2f||',log2(Para.p1))   ;  fprintf('Best_v_sig=%.2f||',log2(Para.v_sig));
% fprintf('Best_kp1=%.2f||',log2(Para.kpar.kp1)) ; fprintf('Best_tao=%.2f||\n',Para.p3) ; fprintf('%s\n', repmat('=', 1, 50));
end
