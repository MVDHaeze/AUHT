function y = IAUHT1D(x,w,cc);

%  IAUHT1D -- ThreshLab/Trees/ Inverse Adaptive Unbalanced Haar Transform - 1D
%   Usage
%     y = IAUHT1D(x,w,cc);
%     y = IAUHT1D(w,cc);
%   Inputs
%     x      real vector; grid-locations of observations (time, space)
%     w      vector or matrix containing offset/detail coefficients
%     cc     permutation of (1:length(y)); ordered list of splitting points
%   Outputs
%     y      real vector; reconstructed response variables
%   Description
%     Reconstruction from adaptive unbalanced Haar transform.
%   Note
%   See also
%     help FAUHT1D

n = max(size(x));
if nargin<3, cc = w; w = x; x = makegrid(n,0); end
x = column(x); if size(w,1) ~= n, w=w'; end
m = size(w,2);
M = row(initmom(x)); M([1 n]) = 2*M([1 n]);
y = ones(n,1)*w(1,1:m);
II = [0 n];
for k = 2:n,
   c = cc(k);
   i = max(find(II<c));
   II = [II(1:i) c II(i+1:k)];
   IL = (II(i)+1:II(i+1)); IR = (II(i+1)+1:II(i+2));
   MIL = sum(M(IL)); MIR = sum(M(IR));
   a = MIR/(MIL+MIR);
   y(IL,1:m) = y(IL,1:m) - a*w(k,1:m);
   y(IR,1:m) = y(IR,1:m) + (1-a)*w(k,1:m);
end

