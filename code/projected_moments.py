"""Check projected sign moment ratios exactly and in large structured projections."""
from fractions import Fraction as Q
from math import comb, exp, isqrt, log1p, prod
from itertools import product


def double_factorial(k):
    return prod(range(k,0,-2))


def collision_exact(coefficients,s):
    square_sum=sum(a*a for a in coefficients)
    norm=square_sum**s
    expected=Q(0)
    for draws in product(range(len(coefficients)),repeat=s):
        counts=[0]*len(coefficients)
        weight=1
        for label in draws:
            counts[label]+=1
            weight*=coefficients[label]**2
        expected+=Q(weight,norm*prod(double_factorial(2*k-1) for k in counts))
    return expected


def sign_exact(coefficients,s):
    total=sum(sum(a*b for a,b in zip(coefficients,row))**(2*s)
              for row in product((-1,1),repeat=len(coefficients)))
    return Q(total,2**len(coefficients)*sum(a*a for a in coefficients)**s*double_factorial(2*s-1))


def structured(n,s,mode):
    # Binomial probability ratios are built around the mode to avoid underflow.
    d=n//2
    log_gaussian_excess=sum(log1p(2*j/d) for j in range(s))
    if mode=='coordinate':
        return exp(-log_gaussian_excess)
    middle=d//2
    cutoff=25*isqrt(d)+3*s+2
    indices=range(max(1,middle-cutoff),min(d,middle+cutoff)+1)
    probs={middle:1.}
    for h in range(middle,min(d,middle+cutoff)):
        probs[h+1]=probs[h]*(d-h)/(h+1)
    for h in range(middle,max(1,middle-cutoff),-1):
        probs[h-1]=probs[h]*h/(d-h+1)
    # If d is small this omits X=0, whose moment is zero but whose probability counts.
    p_zero=probs.get(1,0.)/d if min(indices)==1 else 0.
    return sum(probs[h]*exp(s*log1p((2*h-d)/d)-log_gaussian_excess)
               for h in indices)/(sum(probs.values())+p_zero)


if __name__=='__main__':
    count=0
    for coefficients in [(1,),(1,1),(2,-1,3),(0,1,2,4)]:
        for s in range(1,6):
            assert collision_exact(coefficients,s)==sign_exact(coefficients,s)
            count+=1
    print('# exact linear-form checks',count)
    count=0
    for d in [2,4,8,16,32]:
        for s in range(1,10):
            exact=Q(sum(comb(d,h)*(2*h)**s for h in range(d+1)),
                    2**d*prod(d+2*j for j in range(s)))
            assert abs(float(exact)-structured(2*d,s,'pair'))<1.e-12
            count+=1
    print('# binomial calculation checks',count)
    print('n\td\ts\tprojection\tratio\tfinite_prediction\tlimit')
    for n in [2**12,2**16,2**20,2**24]:
        s=isqrt(n)
        for mode,loss in [('coordinate',2),('pair',1)]:
            ratio=structured(n,s,mode)
            predicted=exp(-loss*s*(s-1)/n)
            print(n,n//2,s,mode,'%.11g'%ratio,'%.11g'%predicted,'%.11g'%exp(-loss),sep='\t')
