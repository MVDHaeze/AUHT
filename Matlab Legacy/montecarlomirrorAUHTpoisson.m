function mhat = montecarlomirrorAUHTpoisson(x,mu,gam,kk);

% montecarlomirrorAUHTpoisson - ThreshLab/Trees - Mirror correction in 
%                            regression tree pruning with Poisson observations
%   Usage
%     mhat = montecarlomirrorAUHTpoisson(x,mu,gam,kmax);
%   Inputs
%     x    locations (time/space) of observations (default equispaced on [0,1])
%     mu   Poisson intensities (expected responses) in x
%     gam  parameter in FAUHT1D (default 1)
%     kmax integer; maximum size of subtree (default length(x))
%     kk   integer vector; subtree sizes in which montecarlomirrorAUHT is
%          evaluated (default 1:length(x))
%   Outputs
%     mhat numerically (Monte-Carlo) computed approximation of offset between
%          degrees of freedom after selection and selection size (mirror)
%   Note
%     The Poisson intensity mu also fixes the variances, which are included in
%     the definition of the mirror (see also Note in montecarlomirrorAUHT)
%   See also
%     help montecarlomirrorAUHT
%     help FAUHT1D


n = length(x);
if nargin<2, mu = x; x = makegrid(n,0); end
if n==1, n = x; x = makegrid(n,0); end
if length(mu)==1,
   gam = mu; mu = x; n = length(mu); x = makegrid(n,0);
end
if nargin<3, gam = NaN; end
if nargin<4, kk = NaN; end
if max(size(gam))>1 | (gam(1)>3 & gam(1)-floor(gam(1))<tol), 
% i.e., if the third argument is a vector or a large integer, then:
   gamkk = kk; kk = gam; gam=gamkk;
end
if isnan(kk(1)), kk = n; end, if isnan(gam(1)), gam = 1; end
if length(kk)>1, kmax = max(kk); else, kmax = kk; kk = (1:kmax); end

Y = poissonnoise(mu);
[w cc parents] = FAUHT1D(x,Y,gam);
I = eye(n);
Wt = FAUHT1Dfromrefinement(x,I,cc);
v = FAUHT1Dfromrefinement(x,mu,cc);
Sigmaw = Wt*diag(mu)*Wt';
stdevw = row(sqrt(diag(Sigmaw)));
w = row(w); v = row(v);
w = w./stdevw;
v = v./stdevw;
Z = w-v;

[sumw2subtree subtrees] = maxmassubtree(w.^2,parents,kmax);
sumZ2subtree = zeros(1,kmax);
for k=1:kmax, sumZ2subtree(k) = norm(Z(subtrees{k}))^2; end

mhat = (sumZ2subtree(kk)-kk)/n;
