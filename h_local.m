function h = h_local(yd, P)
%h_local  距入口 yd [m] 处的局部膜系数（向量化），供 FaceLoad 函数句柄调用。
%   独立文件形式：无论主脚本整文件运行、分节/F9 运行，还是被合并进
%   其他脚本，本函数都能被 MATLAB 解析到（脚本/函数文件末尾的局部函数
%   在分节运行或代码被复制合并时不可见，会导致 solve 预检查报
%   "Unrecognized function or variable 'h_local'"）。
h = hausenBC(yd, P);
end
