function [P,phi] = DPcaculate(X,T_Y, A_X, P_Y, A_Y, DV, KP, ptype)
Ptype = num2str(ptype);
P_Y(P_Y==-1)=0;%%
A_Y(A_Y==-1)=0;%%
% T_Y(T_Y==-1)=0;%%
switch  Ptype
    case 'A_Y'
        P_Y=P_Y;
        P = P_Y*P_Y';
        phi=P_Y;
    case 'DV'
        DV=DV./norm(DV,2);
        P = DV*DV';
        phi=DV;
    case 'Zero'
        P=zeros(size(X,1),size(X,1));
        tao=0;
        phi=zeros(size(X,1),1);
    case 'Kernel'
        K=KerF(X,KP,A_X);
        P_=zeros(size(K,1),size(K,1));
        phi=zeros(size(K,1),1);
        for i = 1:size(K,2)
            phi_m{i}=K(:,i)./norm(K(:,i),2);
            P_=P_+phi_m{i}*phi_m{i}';
            phi=phi+phi_m{i};
        end
        P=P_./size(K,2);
        phi=sum(P,2);
    case  'PCA'
        [coeff, score, latent, ~, explained] = pca(A_X);
        Phi=score(:,1)./norm(score(:,1),2);        
        P=Phi*Phi';
        phi=score(:,1);
    case  'feature'
        A_Y(A_Y==0)=-1;
        model = LIB_train(T_Y , X , '-t 0 -c 1 -q');
        w = model.SVs' * model.sv_coef;
        ind=find(max(abs(w')));
        P=X(:,ind)*X(:,ind)';
        phi=X(:,ind);
    case  'Spearman1'
        relation=corr(X,T_Y,'type',"Spearman");
        ind=find(relation==max(relation));
        P=X(:,ind)*X(:,ind)';
        phi=X(:,ind);
    case  'Kendall1'
        relation=corr(A_X,A_Y,'type',"Kendall");
        ind=find(relation==max(relation));
        P=X(:,ind)*X(:,ind)';
        phi=X(:,ind);
    case  'pearson1'
        relation=corr(A_X,A_Y,'type',"pearson");
        ind=find(relation==max(relation));
        P=X(:,ind)*X(:,ind)';
        phi=X(:,ind);
    case  'Spearman2'
        relation=corr(A_X,A_Y,'type',"Spearman");
        [secondorder,secondidx]=sort(relation,"descend");
        nancount=sum(isnan(relation));
        idx=secondidx(nancount+2);
        P=X(:,idx)*X(:,idx)';
        phi=X(:,idx);
    case  'Kendall2'
        relation=corr(A_X,A_Y,'type',"Kendall");
        [secondorder,secondidx]=sort(relation,"descend");
        nancount=sum(isnan(relation));
        idx=secondidx(nancount+2);
        P=X(:,idx)*X(:,idx)';
        phi=X(:,idx);
    case  'pearson2'
        relation=corr(A_X,A_Y,'type',"pearson");
        [secondorder,secondidx]=sort(relation,"descend");
        nancount=sum(isnan(relation));
        idx=secondidx(nancount+2);
        P=X(:,idx)*X(:,idx)';
        phi=X(:,idx);
    case  'Spearman_T'
        relation=corr(X,T_Y,'type',"Spearman");
        ind=find(relation==max(relation));
        P=X(:,ind)*X(:,ind)';
        phi=X(:,ind);
    case  'T_Y'
        P=T_Y*T_Y';
        phi=T_Y;
    case 'X'
        P_X=zeros(size(X,1),size(X,1));
        for i = 1:size(X,2)
            P_X=P_X+X(:,i)*X(:,i)';
        end
        P=P_X./size(X,2);
        phi=P_X;
    case 'Ram_X'
        i = randi(size(X,2));
        P=X(:,i)*X(:,i)';
    case 'XX'
        XX=X*X';
        P_XX=zeros(size(XX,1),size(XX,1));
        for i = 1:size(XX,2)
            for j=i:size(XX,2)
                P_XX=P_XX+XX(:,i).*XX(:,j);
            end
        end
        P=P_XX./size(XX,2);
        phi=P_XX;
    case 'Ram_XX'
        XX=X*X';
        i = randi(size(XX,2));
        j=randi(size(XX,2));
        P=XX(:,i)*XX(:,j)';
    case 'one'
        P=ones(size(X,1),1)*ones(size(X,1),1)';
        phi=ones(size(X,1),1);
end
end