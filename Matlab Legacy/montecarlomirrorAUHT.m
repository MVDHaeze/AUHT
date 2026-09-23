function mhat1 = montecarlomirrorAUHT(x,gam,kk)

% montecarlomirrorAUHTn - ThreshLab/Trees - Mirror correction for Mallows's Cp  
%                                           in regression tree pruning (CART)
%   Usage
%     mhat1 = montecarlomirrorAUHTn(x,gam,kmax);
%     mhat = stdev^2*montecarlomirrorAUHTn(x,gam,kmax);
%   Inputs
%     x    locations (time/space) of observations (default equispaced on [0,1])
%     gam  real; parameter in FAUHT1D (default 1)
%     kmax integer; maximum size of subtree (default length(x))
%     kk   integer vector; subtree sizes in which montecarlomirrorAUHT is
%          evaluated (default 1:length(x))
%   Outputs
%     mhat1 numerically (Monte-Carlo) computed approximation of offset between
%           degrees of freedom after selection and selection size (mirror)
%   Note
%     publications on the mirror correction adopt
%        mirror = (nu-kappa)*stdev^2/n, hence mhat = (nuhat-kappa)*stdev^2/n
%                                                  = mhat1*stdev^2
%             (with nu as d.o.f. and kappa as model size)
%     as definition. In this routine, stdev^2 is not involved. Hence, the
%     output should be multiplied with stdev^2 in order to correspond to the
%     definition used in the publications.
%   See also
%     help montecarlomirrorAUHT
%     help FAUHT1D


tol = 1.e-10;
if length(x)==1, n = x; x = makegrid(n,0); else, n = length(x); end
if nargin<2, gam = NaN; end
if nargin<3, kk = NaN; end
if max(size(gam))>1 | (gam(1)>3 & gam(1)-floor(gam(1))<tol), 
% i.e., if the second argument is a vector or a large integer, then:
   gamkk = kk; kk = gam; gam=gamkk;
end
if isnan(kk(1)), kk = n; end, if isnan(gam(1)), gam = 1; end
if length(kk)>1, kmax = max(kk); else, kmax = kk; kk = (1:kmax); end
Z = randn(1,n);
[w cc parents] = FAUHT1D(x,Z,gam);
I = eye(n);
Wt = FAUHT1Dfromrefinement(x,I,cc);
Sigmaw = Wt*Wt';
stdevw = row(sqrt(diag(Sigmaw)));
w = w./stdevw;

[sumZ2subtree subtrees] = maxmassubtree(w.^2,parents,kmax);

mhat1 = (sumZ2subtree(kk)-kk)/n;
