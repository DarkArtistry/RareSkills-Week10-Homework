import numpy as np
import galois

# Define GF(79)
GF = galois.GF(79)

# Define the matrices
A = np.array([[0,0,3,0,0,0],
               [0,0,0,0,1,0],
               [0,0,1,0,0,0]])

B = np.array([[0,0,1,0,0,0],
               [0,0,0,1,0,0],
               [0,0,0,5,0,0]])

C = np.array([[0,0,0,0,1,0],
               [0,0,0,0,0,1],
               [-3,1,1,2,0,-1]])

# convert to GF(79) - negative values become congruent elements
# e.g. -3 mod 79 = 76, -1 mod 79 = 78
A_gf = GF(A % 79)
B_gf = GF(B % 79)
C_gf = GF(C % 79)

print("Matrices in GF(79):")
print(f"A =\n{A_gf}\n")
print(f"B =\n{B_gf}\n")
print(f"C =\n{C_gf}\n")

# pick values for x and y
# 100 mod 79 = 21
x = GF(100 % 79)
y = GF(100 % 79)

# this is our original formula in GF(79)
v1 = GF(3) * x * x
v2 = v1 * y
out = GF(3)*x*x*y + GF(5)*x*y - x - GF(2)*y + GF(3)

# the witness vector with the intermediate variables inside
w = GF(np.array([1, out, x, y, v1, v2]))

# Verify R1CS in GF(79)
result = np.matmul(C_gf, w) == np.multiply(np.matmul(A_gf, w), np.matmul(B_gf, w))
assert result.all(), "result contains an inequality"
print("R1CS verified in GF(79)!\n")
print(f"Witness: w = {w}\n")


# Step 1: Lagrange interpolation for each column over GF(79)
# evaluation points: x = 1, 2, 3 (one per constraint row)
xs = GF(np.array([1, 2, 3]))

def interpolate_column(col):
    return galois.lagrange_poly(xs, col)

# interpolate each column of A, B, C. apply_along_axis applies the function to each column of the matrix (axis 0 = down the rows)
A_polys = np.apply_along_axis(interpolate_column, 0, A_gf)
B_polys = np.apply_along_axis(interpolate_column, 0, B_gf)
C_polys = np.apply_along_axis(interpolate_column, 0, C_gf)

print("=" * 60)
print("STEP 1: Column Polynomials (Lagrange Interpolation)")
print("=" * 60)

print("\nPolynomials in A:")
for i, p in enumerate(A_polys):
    print(f"  col{i+1}: {p}")

print("\nPolynomials in B:")
for i, p in enumerate(B_polys):
    print(f"  col{i+1}: {p}")

print("\nPolynomials in C:")
for i, p in enumerate(C_polys):
    print(f"  col{i+1}: {p}")

# verify interpolation
for i in range(6):
    for j, xp in enumerate(xs):
        assert A_polys[i](xp) == A_gf[j, i], f"A col{i+1} failed at x={xp}"
        assert B_polys[i](xp) == B_gf[j, i], f"B col{i+1} failed at x={xp}"
        assert C_polys[i](xp) == C_gf[j, i], f"C col{i+1} failed at x={xp}"

print("\nAll interpolations verified!")


# Step 2: Combine column polynomials using witness
# A(x) = sum( w_i * A_col_i(x) )
from functools import reduce

def inner_product_polys(polys, witness):
    mul_ = lambda x, y: x * y
    sum_ = lambda x, y: x + y
    return reduce(sum_, map(mul_, polys, witness))

Ax = inner_product_polys(A_polys, w)
Bx = inner_product_polys(B_polys, w)
Cx = inner_product_polys(C_polys, w)

print("\n" + "=" * 60)
print("STEP 2: Combine with witness to form A(x), B(x), C(x)")
print("=" * 60)

print(f"\nA(x) = {Ax}")
print(f"B(x) = {Bx}")
print(f"C(x) = {Cx}")

# verify A(x)*B(x) = C(x) at x = 1, 2, 3
print("\nVerify A(x)*B(x) = C(x) at x = 1, 2, 3:")
for xp in xs:
    a_val = Ax(xp)
    b_val = Bx(xp)
    c_val = Cx(xp)
    check = "pass" if a_val * b_val == c_val else "FAIL"
    print(f"  x={xp}: A({xp})*B({xp}) = {a_val} * {b_val} = {a_val * b_val},  C({xp}) = {c_val}  {check}")


# Step 3: Compute A(x)*B(x) - C(x) and divide by T(x)
print("\n" + "=" * 60)
print("STEP 3: Compute H(x) = (A(x)*B(x) - C(x)) / T(x)")
print("=" * 60)

# T(x) = (x - 1)(x - 2)(x - 3) in GF(79)
t = (galois.Poly([1, 79 - 1], field=GF) *
     galois.Poly([1, 79 - 2], field=GF) *
     galois.Poly([1, 79 - 3], field=GF))

print(f"\nT(x) = {t}")

AB_minus_C = Ax * Bx - Cx
print(f"\nA(x)*B(x) - C(x) = {AB_minus_C}")

h = AB_minus_C // t
remainder = AB_minus_C % t

print(f"\nH(x) = {h}")
print(f"Remainder = {remainder}")


# Final verification
print("\n" + "=" * 60)
print("STEP 4: Final Verification")
print("=" * 60)

assert Ax * Bx == Cx + h * t, "QAP verification failed!"
print(f"\nA(x)*B(x) = {Ax * Bx}")
print(f"C(x) + H(x)*T(x) = {Cx + h * t}")
print("\nA(x)*B(x) == C(x) + H(x)*T(x)  -- QAP verified over GF(79)!")
