function [PredY,model] = MVLUSI(TestX,Data,Para)
%---------- Initiation ----------
eps=Para.eps;
gamma_u = Para.p1;%kp
gamma_v = Para.p1;%kp
tao =Para.p3;
X_u = Data.XA;
X_v = Data.XB;
Y = Data.Y;
N=length(Y);
K_u = KerF(X_u,Para.kpar,X_u);
KT_u = KerF(TestX.A,Para.kpar,X_u)';
K_v = KerF(X_v,Para.kpar,X_v);
KT_v = KerF(TestX.B,Para.kpar,X_v)';

V_u = (1-tao)*Para.V_u; P_u = tao*Para.P_u;
V_v = (1-tao)*Para.V_v; P_v = tao*Para.P_v;

% 获取问题维度
n = size(K_u, 1); % 样本数量
m_u = size(K_u, 2); % A_u的维度
m_v = size(K_v, 2); % A_v的维度


% 构造二次规划的目标函数矩阵
% 目标函数: min (1/2)x'*H*x + f'*x
% 其中 x = [A_u; A_v; c_u; c_v]

% 构造H矩阵 (Hessian矩阵)
M_u = V_u + P_u;
M_v = V_v + P_v;

% 扩展矩阵以包含偏置项
K_u_ext = [K_u, ones(n, 1)]; % [K_u, 1]
K_v_ext = [K_v, ones(n, 1)]; % [K_v, 1]

% 构造H矩阵的分块
H_uu = K_u_ext' * M_u * K_u_ext + blkdiag(gamma_u * K_u, 0);
H_vv = K_v_ext' * M_v * K_v_ext + blkdiag(gamma_v * K_v, 0);

% 完整H矩阵 (分块对角)
H = blkdiag(H_uu, H_vv);

% 构造f向量
f_u = -2 * K_u_ext' * M_u * Y;
f_v = -2 * K_v_ext' * M_v * Y;
f = [f_u; f_v];

% 处理绝对值约束：转化为两个线性不等式约束
% |f_u - f_v| <= epsilon_u 等价于：
%   f_u - f_v <= epsilon_u
%   f_v - f_u <= epsilon_u

% 构造约束矩阵 A*x <= b
% 第一个约束: f_u - f_v <= epsilon_u
A1 = [K_u_ext, -K_v_ext];
% f^u >= 0 等价于 -K_u_aug * [A^u; c^u] <= 0
% A_fu_lb = -[K_u, ones(N,1), zeros(N, m_v), zeros(N,1)];
% b_fu_lb = zeros(N, 1);
% % f^u <= 1 等价于 K_u_aug * [A^u; c^u] <= 1
% A_fu_ub = [K_u, ones(N,1), zeros(N, m_v), zeros(N,1)];
% b_fu_ub = ones(N, 1);
% % f^v >= 0
% A_fv_lb = -[zeros(N, m_u), zeros(N,1), K_v, ones(N,1)];
% b_fv_lb = zeros(N, 1);
% % f^v <= 1
% A_fv_ub = [zeros(N, m_u), zeros(N,1), K_v, ones(N,1)];
% b_fv_ub = ones(N, 1);
% 第二个约束: f_v - f_u <= epsilon_u
A2 = [-K_u_ext, K_v_ext];

% 组合约束矩阵
% A = [A1; A2];
% A = [ones(1,m_u)*A1;Y'*A1;A_fu_lb;A_fu_ub;A_fv_lb;A_fv_ub];
% A = [ones(1,m_u)*A1;Y'*A1];
A = [ones(1,m_u)*A1;Y'*A1;ones(1,m_u)*A2;Y'*A2];
% b = [eps * ones(n, 1); eps * ones(n, 1)];
% b = [eps;eps;b_fu_lb; b_fu_ub; b_fv_lb; b_fv_ub];
b = [eps;eps;eps;eps];

% 设置quadprog选项
options = optimoptions('quadprog', ...
    'Algorithm', 'interior-point-convex', ...
    'Display', 'off');

% 调用二次规划求解器
H=(H+H')./2;
[x_opt, fval] = quadprog(H, f, A, b, [], [], [], [], [], options);

% 提取最优解
A_u = x_opt(1:m_u);
c_u = x_opt(m_u+1);
A_v = x_opt(m_u+2:m_u+1+m_v);
c_v = x_opt(end);


% kuinv=inv(2*KerX_u'*(V_u+P_u)*KerX_u+2*gam_u*KerX_u+10^-7*eye(size(KerX_v)));
% kvinv=inv(2*KerX_v'*(V_v+P_v)*KerX_v+2*gam_v*KerX_v+10^-7*eye(size(KerX_v)));
% A_u1y=kuinv*2*KerX_u'*(V_u+P_u)*ones(1,N)';
% A_u1c=kuinv*2*KerX_u'*(V_u+P_u)*Y;
% A_u2=kuinv*KerX_u'*ones(1,N)';
%
% A_v1y=kvinv*2*KerX_v'*(V_v+P_v)*ones(1,N)';
% A_v1c=kvinv*2*KerX_v'*(V_v+P_v)*Y;
% A_v2=kvinv*KerX_v'*ones(1,N)';
%
% c_u1=(ones(1,N)*(V_u+P_u)*Y+ones(1,N)*(V_u+P_u)*KerX_u*A_u1y)./(ones(1,N)*(V_u+P_u)*KerX_u*A_u1c+ones(1,N)*(V_u+P_u)*ones(1,N)');
% c_u2=(ones(1,N)*(V_u+P_u)*KerX_u*A_u2-1)./(ones(1,N)*(V_u+P_u)*KerX_u*A_u1c+ones(1,N)*(V_u+P_u)*ones(1,N)');
%
% c_v1=(ones(1,N)*(V_v+P_v)*Y+ones(1,N)*(V_v+P_v)*KerX_v*A_v1y)./(ones(1,N)*(V_v+P_v)*KerX_v*A_v1c+ones(1,N)*(V_v+P_v)*ones(1,N)');
% c_v2=(ones(1,N)*(V_v+P_v)*KerX_v*A_v2-1)./(ones(1,N)*(V_v+P_v)*KerX_v*A_v1c+ones(1,N)*(V_v+P_v)*ones(1,N)');
%
% H1=[-(c_u2*A_u1c+A_u2)';(c_u2*A_u1c+A_u2)';(c_u1*A_u1c-A_u1y)'];
% H2=[-(c_v2*A_v1c+A_v2)';(c_v2*A_v1c+A_v2)';(c_v1*A_v1c-A_v1y)'];
% H=gam_u*H1*KerX_u*H1'+gam_v*H2*KerX_v*H2';
%
% f11=c_u2*KerX_u*A_u1c+KerX_u*A_u2+c_u2*ones(1,N)';
% f12=-f11;
% f13=-c_u1*KerX_u*A_u1c-KerX_u*A_u1y+c_u1*ones(1,N)'-Y;
% f21=c_v2*KerX_v*A_v1c+KerX_v*A_u2+c_v2*ones(1,N)';
% f22=-f11;
% f23=-c_v1*KerX_v*A_v1c-KerX_v*A_v1y+c_v1*ones(1,N)'-Y;
% f1=[f11'*(V_u+P_u)*Y;f12'*(V_u+P_u)*Y;f13'*(V_u+P_u)*Y];
% f2=[f21'*(V_v+P_v)*Y;f22'*(V_v+P_v)*Y;f23'*(V_v+P_v)*Y];
% f=(f1+f2+[eps;eps;0]);
% A=[1,0,0;0,1,0;0,0,1];
% b=[0,0,0];
% Aeq=[0,0,1];
% beq=1;
% lb=[0,0,0];
% gamma = quadprog((H+H')./2, f, -A, b, Aeq, beq, lb,[],[],global_options);
% gamma_p=gamma(1);
% gamma_n=gamma(2);
% c_u=c_u1-(gamma_p-gamma_n)*c_u2;
% c_v=c_v1-(gamma_p-gamma_n)*c_v2;
% A_u=c_u*A_u1c-A_u1y-(gamma_p-gamma_n)*A_u2;
% A_v=c_v*A_v1c-A_v1y-(gamma_p-gamma_n)*A_v2;

%---------- Output----------
model.Fu=(A_u'*KT_u)'+c_u;
model.Fv=(A_v'*KT_v)'+c_v;
model.Ftrainu=(A_u'*K_u)'+c_u;
model.Ftrainv=(A_v'*K_v)'+c_v;
FTrn = ((A_u'*K_u)'+c_u+(A_v'*K_v)'+c_v)./2;%% Y.Trn output
FTst = ((A_u'*KT_u)'+c_u+(A_v'*KT_v)'+c_v)./2;%%Y.test output
% FTst = (A'*KerTstX)'+c+Para.modeldv;%%Y.test output
ftst = FTst-0.5;
ftrn = FTrn-0.5;
PredY.tst = sign(ftst);
PredY.trn = sign(ftrn);
model.ftst = FTst;
model.u = (A_u'*KT_u)'+c_u;
model.v = (A_v'*KT_v)'+c_v;
% model.f = f;
% model.trnX = Data.X;
% model.prob=f;
% if Para.drw == 1
%     drw.ds = f;
%     drw.ss1 = drw.ds - 1;
%     drw.ss2 = drw.ds + 1;
%     model.drw = drw;
%     model.twin = 0;
% end
end