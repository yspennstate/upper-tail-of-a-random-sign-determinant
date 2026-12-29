"""Exact sign-determinant moment check by dephasing to a uniform binary matrix."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import comb, factorial, isqrt, lgamma, log, prod


def check(n):
    m = n-1
    terms = []
    for p in permutations(range(m)):
        parity = sum(p[i] > p[j] for i in range(m) for j in range(i+1, m))
        terms.append((sum(1 << (i*m+p[i]) for i in range(m)), (-1)**parity))
    hist = Counter()
    for bits in range(1 << (m*m)):
        det = sum(sign for mask, sign in terms if mask & bits == mask)
        hist[abs(det) * (1 << m)] += 1
    for s in (1, 2, 3, 5):
        moment = Fraction(sum(count * x**(2*s) for x, count in hist.items()), hist.total())
        gauss = prod(d+2*j for d in range(1, n+1) for j in range(s))
        normalized = prod(comb(n+2*j, 2*j) for j in range(s))
        assert gauss == normalized * factorial(n)**s
        assert moment <= gauss and (s != 1 or moment == factorial(n))
        print(n, s, moment, gauss, sep='\t')


if __name__ == '__main__':
    print("n\ts\tactual_even_moment\tgaussian_bound")
    for n in range(2, 6):
        check(n)
    print("n\ts\tfinite_threshold_t\t(t-leading)/sqrt(n)")
    for n in (100, 1000, 10000, 100000, 1000000):
        s = isqrt(n)
        # lgamma suffices for this floating-point threshold check.
        h = sum(lgamma(n+2*j+1)-lgamma(n+1)-lgamma(2*j+1) for j in range(1,s))
        t = (h+n*log(n)/2)/(2*s)
        print(n, s, round(t,5), round(t/n**0.5-log(n)/2,6), sep='\t')
