import numpy as np
from numpy.polynomial import polynomial as P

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

# pick values for x and y
x = 100
y = 100

# this is our original formula
out = 3 * x * x * y + 5 * x * y - x - 2*y + 3
v1 = 3*x*x
v2 = v1 * y
w = np.array([1, out, x, y, v1, v2])

# Verify R1CS
result = C.dot(w) == np.multiply(A.dot(w), B.dot(w))
assert result.all(), "result contains an inequality"
print("R1CS verified!\n")
print(f"Witness: w = {w}\n")


# Step 1: Lagrange interpolation for each column of A, B, C
# Evaluation points: x = 1, 2, 3 (one per constraint row)
eval_points = np.array([1, 2, 3])

def lagrange_interpolate(xs, ys):
    """
    Lagrange interpolation returning coefficients in
    descending order: [coeff_x^2, coeff_x, constant]
    """
    # Using numpy polyfit for degree 2
    # But we'll do it manually to match hand computation
    x1, x2, x3 = xs
    y1, y2, y3 = ys

    # L1 basis: (x-x2)(x-x3) / (x1-x2)(x1-x3)
    # L2 basis: (x-x1)(x-x3) / (x2-x1)(x2-x3)
    # L3 basis: (x-x1)(x-x2) / (x3-x1)(x3-x2)

    # Build each basis as polynomial coefficients [x^2, x, const]
    # (x-a)(x-b) = x^2 - (a+b)x + ab
    L1_num = np.array([1, -(x2+x3), x2*x3])  # (x-2)(x-3)
    L1_den = (x1-x2)*(x1-x3)

    L2_num = np.array([1, -(x1+x3), x1*x3])  # (x-1)(x-3)
    L2_den = (x2-x1)*(x2-x3)

    L3_num = np.array([1, -(x1+x2), x1*x2])  # (x-1)(x-2)
    L3_den = (x3-x1)*(x3-x2)

    result = y1 * L1_num / L1_den + y2 * L2_num / L2_den + y3 * L3_num / L3_den
    return result

def poly_to_str(coeffs):
    """Convert descending-order coefficients to readable string, any degree."""
    degree = len(coeffs) - 1
    terms = []
    for i, c in enumerate(coeffs):
        power = degree - i
        if c == 0:
            continue
        c_val = int(c) if c == int(c) else c
        # sign handling
        if terms:
            sign = " + " if c_val > 0 else " - "
            c_display = abs(c_val)
        else:
            sign = "" if c_val > 0 else "-"
            c_display = abs(c_val)
        # term formatting
        if power == 0:
            terms.append(f"{sign}{c_display}")
        elif power == 1:
            coeff_str = "" if c_display == 1 else str(c_display)
            terms.append(f"{sign}{coeff_str}x")
        else:
            coeff_str = "" if c_display == 1 else str(c_display)
            terms.append(f"{sign}{coeff_str}x^{power}")
    if not terms:
        return "0"
    return "".join(terms)

def eval_poly(coeffs, x):
    """Evaluate polynomial with descending coefficients at x"""
    return sum(c * x**( len(coeffs) - 1 - i) for i, c in enumerate(coeffs))

# Interpolate all column polynomials
print("=" * 60)
print("STEP 1: Column Polynomials (Lagrange Interpolation)")
print("=" * 60)

matrices = {'A': A, 'B': B, 'C': C}
col_polys = {'A': [], 'B': [], 'C': []}

for name, M in matrices.items():
    print(f"\nPolynomials in {name}:")
    for col in range(6):
        ys = M[:, col].astype(float)
        coeffs = lagrange_interpolate(eval_points, ys)
        # Round to avoid floating point noise
        coeffs = np.round(coeffs, 10)
        col_polys[name].append(coeffs)

        points_str = ", ".join([f"({eval_points[i]}, {int(ys[i])})" for i in range(3)])
        print(f"  col{col+1}: {points_str}  ->  {poly_to_str(coeffs)}")

        # Verify interpolation
        for i, xp in enumerate(eval_points):
            val = eval_poly(coeffs, xp)
            assert abs(val - ys[i]) < 1e-6, f"Interpolation failed at x={xp}: got {val}, expected {ys[i]}"

print("\nAll interpolations verified!")


# Step 2: Combine column polynomials using witness
# A(x) = sum( w_i * A_col_i(x) )
print("\n" + "=" * 60)
print("STEP 2: Combine with witness to form A(x), B(x), C(x)")
print("=" * 60)

def combine_polys(col_poly_list, witness):
    result = np.zeros(3)
    for i, wi in enumerate(witness):
        result += wi * col_poly_list[i]
    return result

Ax = combine_polys(col_polys['A'], w)
Bx = combine_polys(col_polys['B'], w)
Cx = combine_polys(col_polys['C'], w)

print(f"\nA(x) = {poly_to_str(Ax)}")
print(f"B(x) = {poly_to_str(Bx)}")
print(f"C(x) = {poly_to_str(Cx)}")

# Verify at evaluation points
print("\nVerify A(x)·B(x) = C(x) at x = 1, 2, 3:")
for xp in eval_points:
    a_val = eval_poly(Ax, xp)
    b_val = eval_poly(Bx, xp)
    c_val = eval_poly(Cx, xp)
    print(f"  x={xp}: A({xp})·B({xp}) = {int(a_val)} × {int(b_val)} = {int(a_val*b_val)},  C({xp}) = {int(c_val)}  {'✓' if abs(a_val*b_val - c_val) < 1e-6 else '✗'}")


# Step 3: Compute A(x)·B(x) - C(x)
print("\n" + "=" * 60)
print("STEP 3: Compute A(x)·B(x) − C(x)")
print("=" * 60)

# Multiply A(x) and B(x) using np.polymul (descending order)
AB = np.polymul(Ax, Bx)
print(f"\nA(x)·B(x) = {poly_to_str(AB)}")

# Subtract C(x) — pad C(x) to same length (degree 4 needs 5 coefficients)
Cx_padded = np.zeros(len(AB))
Cx_padded[-3:] = Cx  # put degree-2 coefficients at the end
AB_minus_C = AB - Cx_padded
print(f"\nA(x)·B(x) − C(x) = {poly_to_str(AB_minus_C)}")


# Step 4: Divide by T(x) = (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6
print("\n" + "=" * 60)
print("STEP 4: Divide by T(x) = (x−1)(x−2)(x−3) = x^3 − 6x^2 + 11x − 6")
print("=" * 60)

T = np.array([1, -6, 11, -6])  # x^3 - 6x^2 + 11x - 6
print(f"\nT(x) = x^3 − 6x^2 + 11x − 6")

H, remainder = np.polydiv(AB_minus_C, T)
# Round to clean up floating point
H = np.round(H, 6)
remainder = np.round(remainder, 6)

print(f"\nH(x) = {np.array2string(H, separator=', ')}")
print(f"H(x) = {poly_to_str(H)}")
print(f"\nRemainder = {np.array2string(remainder, separator=', ')}")

if np.allclose(remainder, 0):
    print("\n Remainder is 0! QAP is satisfied!")
    print("  A(x)·B(x) − C(x) = H(x)·T(x) with no remainder")
else:
    print("\nX Remainder is non-zero! QAP check failed!")


# Final verification: both sides of the equation match
print("\n" + "=" * 60)
print("STEP 5: Final Verification — both sides match")
print("=" * 60)

HT = np.polymul(H, T)
HT = np.round(HT, 6)
print(f"\nH(x)·T(x) = {poly_to_str(HT)}")
print(f"A(x)·B(x) − C(x) = {poly_to_str(AB_minus_C)}")

if np.allclose(HT, AB_minus_C):
    print("\nBoth sides are equal! QAP fully verified!")
else:
    print("\nSides do not match!")
