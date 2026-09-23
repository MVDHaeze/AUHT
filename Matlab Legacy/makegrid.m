function x = makegrid(n,gridID,varargin)

% makegrid -- ThreshLab/Tests/
%  Usage
%    x = makegrid(n,gridID,realrandom);
%    x = makegrid(n,gridID);
%    x = makegrid(n);
%    x = makegrid(n,gridID,[a b]);
%  Inputs
%    n          integer, size of output vector
%    gridID     integer or string, default 0
%    realrandom boolean, default false
%    [a b]      pair of real values: interval: a = x(1); b = x(n);
%               defaults a = 0; b = 1; except for regular grids, then default 
%               is a = 1/n
%  Outputs
%    x      real ordered vector with entries in [0,1]
%  Description
%    if gridID==0, then x = (1:n)/n;
%    if gridID==1, then x = sort(rand(1,n));
%    other values of gridID create other grids
%    if realrandom==false, then rand is reset to fixed state
%  Note
%  See also
%    help makesignal

if nargin < 2, gridID = 0; end
if ischar(gridID), switch gridID,
case {'regular','equidistant','equi','equispaced'},
   gridID = 0; a = 1/n; 
case {'uniform','randomuniform','uniformrandom'}
   gridID = 1;
case {'cantor','Cantor','devilsstaircase'},
   gridID = 666;
otherwise
   warning('gridID not recognized; makegrid uses regular grid instead')
   gridID = 0; a = 1/n;
end, end

realrandom = NaN;
a = 0; b = 1;
gridoptions = {};
nvarargin = length(varargin);
for k = 1:nvarargin, vark = varargin{k};
   if isnumeric(vark) | islogical(vark),
      dimvark = size(vark,1)*size(vark,2);
      switch dimvark,
      case 1, 
         if ismember(vark,[true false]) & isnan(realrandom),
            realrandom = vark;
         else
            gridoptions = {gridoptions{:},vark};
         end
      case 2,
         a = vark(1); b = vark(2);
      otherwise
         gridoptions = {gridoptions{:},vark};
      end
   else
      gridoptions = {gridoptions{:},vark};
   end
end
if isnan(realrandom), realrandom = false; end

if realrandom == false & gridID > 0,
   rand('seed',931316785);
end

switch gridID
case 0
   x = (0:n-1)/(n-1);
case 1
   x = sort(rand(1,n));  
case 2
   n1 = floor(n/20);
   n2 = n1 + floor(n/200);
   x(1:n1) = rand(size(1:n1));
   x(1:n1) = x(1:n1)/5;
   x(n1+1:n2) = rand(size(n1+1:n2));
   x(n1+1:n2) = 0.2 + x(n1+1:n2)*0.2;
   x(n2+1:n) = rand(size(n2+1:n));
   x(n2+1:n) = 0.4 + x(n2+1:n)*0.6;
   x = sort(x);
case 3
   n1 = floor(n/20);
   n2 = n1 + floor(n/100);
   x(1:n1) = rand(size(1:n1));
   x(1:n1) = x(1:n1)*0.2;
   x(n1+1:n2) = rand(size(n1+1:n2));
   x(n1+1:n2) = 0.2 + x(n1+1:n2)*0.2;
   x(n2+1:n) = rand(size(n2+1:n));
   x(n2+1:n) = 0.4 + x(n2+1:n)*0.6;
   x = sort(x);
case 31
% sparsely sampled interval in the middle
   n1 = floor(47*n/100);
   n2 = n1 + floor(n/20);
   n3 = n2 + floor(n/100);
   x(1:n1) = rand(size(1:n1));
   x(1:n1) = x(1:n1)*0.3;
   x(n1+1:n2) = rand(size(n1+1:n2));
   x(n1+1:n2) = 0.3 + x(n1+1:n2)*0.2;
   x(n2+1:n3) = rand(size(n2+1:n3));
   x(n2+1:n3) = 0.5 + x(n2+1:n3)*0.2;
   x(n3+1:n) = rand(size(n3+1:n));
   x(n3+1:n) = 0.7 + x(n3+1:n)*0.3;
   x = sort(x);
case 32
   % normally distributed samples
   x = sort(randn(1,n));
   x = (x-min(x))/(max(x)-min(x));
case 4
   n3 = floor(n/20);
   n2 = floor(n/100);
   n1 = floor(n/2) - n2 - n3;
   n2 = n1+n2;
   n3 = n2+n3;
   x(1:n1) = rand(size(1:n1));
   x(1:n1) = x(1:n1)/4;
   x(n1+1:n2) = rand(size(n1+1:n2));
   x(n1+1:n2) = 0.25 + x(n1+1:n2)*0.25;
   x(n2+1:n3) = rand(size(n2+1:n3));
   x(n2+1:n3) = 0.5 + x(n2+1:n3)*0.25;
   x(n3+1:n) = rand(size(n3+1:n));
   x(n3+1:n) = 0.75 + x(n3+1:n)*0.25;
   x = sort(x);
case 5 % sort of inverse devil's staircase
   k = n/(n-1);
   x = (0:1);
   nn = length(x);
   while (nn < n)
      xeven = x;
      xodd = xeven(1:nn-1);
      xodd = xodd + rand(size(xodd)).*(xeven(2:nn)-xeven(1:nn-1))/k;
      clear x
      nn = 2*nn-1;
      x(1:2:nn) = xeven;
      x(2:2:nn) = xodd;
      xeven = x;
      xodd = xeven(2:nn);
      xodd = xodd - rand(size(xodd)).*(xeven(2:nn)-xeven(1:nn-1))/k;
      clear x
      nn = 2*nn-1;
      x(1:2:nn) = xeven;
      x(2:2:nn) = xodd;
   end
   x = x(1:n)/x(n);
case 50 % non-random version of case 5
   k = (3/2)*n/(n-1);
   % k = 3*n/(n-1);
   x = (0:1);
   nn = length(x);
   while (nn < n)
      xeven = x;
      xodd = xeven(1:nn-1) + (xeven(2:nn)-xeven(1:nn-1))/k;
      clear x
      nn = 2*nn-1;
      x(1:2:nn) = xeven;
      x(2:2:nn) = xodd;
      xeven = x;
      xodd = xeven(2:nn) - (xeven(2:nn)-xeven(1:nn-1))/k;
      clear x
      nn = 2*nn-1;
      x(1:2:nn) = xeven;
      x(2:2:nn) = xodd;
   end
   x = x(1:n)/x(n);
case 8
   for (i = 1:9) x(i) = (i-1)/8; end
   M = 9;
   while (n - M > 3)
      for (i = 1:4) x(M+i) = (x(i) + x(i+1))/2; end
      M = M + 4;
      x = sort(x);
   end  
case 9
   Gap = 1000;
   k = div(n,4)*2+1;
   x = (1:n);
   x(k) = x(k) + Gap;
   x(k+1:n) = x(k+1:n) + 2*Gap;
   x = x/x(n);
case 16,
   M = ceil(log2(n));
   x = [0 1];  nj = 2;
   for j=1:M,
      u = rand(1,nj-1);
      xe = x; xo = xe(1:nj-1).*u+xe(2:nj).*(1-u);
      nj = 2*nj-1; x(1:2:nj) = xe; x(2:2:nj-1) = xo;
   end
   x = x(1:n)/x(n);
case 17, % uniform or given grid on coarse resolution, then refinement by
         % inserting all other points at once (not by multiresolution) 
   nL = floor(n/10);
   xL = NaN;
   randomrefinement = false;
   if length(gridoptions) > 0, 
      for o=1:length(gridoptions), 
         if isnumeric(gridoptions{o}) | islogical(gridoptions{o}), 
            optionsize = size(gridoptions{o});
            if optionsize == [1 1], 
               if ismember(gridoptions{o},[true false]),
                  randomrefinement = gridoptions{o};
               else
                  nL = gridoptions{o};
               end
            elseif min(optionsize) == 1,
               xL = gridoptions{o};
               nL = length(xL);
            end
         end
      end
   end
   if isnan(xL), xL = sort(rand(1,nL)); end
   xL = (xL-xL(1))/(xL(nL)-xL(1));
   knotsL = round((0:nL-1)*(n-1)/(nL-1)); 
   if randomrefinement == true,
      uu = staircase(0:n-1,knotsL,(0:nL-1)) + rand(1,n);
      uu(knotsL+1) = (0:nL-1); uu = sort(uu);
   else
      uu = (0:n-1)/(n-1)*(nL-1);
   end
   x = polyline(uu,(0:nL-1),xL);
case 610 % extreme case of grid with given homogeneity constant gamma>1; 
         % See Daubechies e.a., Regularity of irregular subdivision (Constr.
	 % Approx.)
   gamma = 5;
   if length(gridoptions) > 0, if isnumeric(gridoptions{1}), 
   if size(gridoptions{1}) == [1 1], gamma = gridoptions{1}; end, end, end
   x = makextrmhomogeneousgrid(n,gamma);
case 620 % non-homogeneous, but dyadically balanced grid with given balance
         % beta
   beta = 1/6;
   if length(gridoptions) > 0, if isnumeric(gridoptions{1}), 
   if size(gridoptions{1}) == [1 1], beta = gridoptions{1}; end, end, end
   % x = (0:1);
   x = (0:2)/2;
   nn = length(x);
   while nn < n,
      xx(1:2:2*nn-1) = x;
      xx(2:2:2*nn-1) = beta*x(1:nn-1) + (1-beta)*x(2:nn);
      nn = length(xx);
      x = xx;
   end
   x = x(1:n)/x(n);
case {666,6660,6661} % devil's staircase, cantor function
   Gap = 1/3;
   if gridID > 1000, Gap = 1/10; end
   if length(gridoptions) > 0, if isnumeric(gridoptions{1}),
   if size(gridoptions{1}) == [1 1], Gap = gridoptions{1}; end, end, end
   x = makecantorgrid(n,Gap,true,realrandom);
otherwise
  x = (1:n)/n;
end
x = a+x*(b-a);
