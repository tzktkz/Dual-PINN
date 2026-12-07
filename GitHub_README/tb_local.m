function tb = tb_local(yd, P)
%tb_local  距入口 yd [m] 处的冷却水主体温度 T_b（向量化），供 FaceLoad
%   函数句柄调用。独立文件形式，原因见 h_local.m 注释。
[~, tb] = hausenBC(yd, P);
end
