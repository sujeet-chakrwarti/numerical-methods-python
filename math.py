import numpy as np 
import scipy as sp
import sympy as sy
import matplotlib.pyplot as plt

def default_function(): 
    print("\n--- Numerical Methods Menu ---")
    print("1. Newton-Raphson method")
    print("2. Bisection method")
    print("3. Secant method")
    print("4. False Position method")
    print("5. Cramer method")
    
    try:
        n = int(input("Enter your chosen method no: "))
        
        if n in [1, 2, 3, 4]:
            fun_str = input("Enter your function (e.g., x**2 - 2): ")
            itr = int(input("Enter number of iterations: "))
            
            if n == 1:
                newton_rapson_method(fun_str, itr)
            elif n == 2:
                bisection_method(fun_str, itr)
            elif n == 3:
                secant_method(fun_str, itr)
            elif n == 4:
                false_position_method(fun_str, itr)
        elif n == 5:
            cramer_method()
        else:
            print("Invalid choice.")
    except Exception as e:
        print(f"An error occurred: {e}")

def newton_rapson_method(fun_str, itr):
    x_sym = sy.Symbol('x')
    f = sy.sympify(fun_str)
    derivative = sy.diff(f, x_sym)
    
    x_val = float(input("Enter initial guess (x0): "))
    
    print("\nNewton-Raphson Iterations:")
    for i in range(itr):
        f_x = float(f.subs(x_sym, x_val))
        df_x = float(derivative.subs(x_sym, x_val))
        
        if df_x == 0:
            print("Error: Derivative is zero. Newton-Raphson fails.")
            return
            
        x_val = x_val - f_x / df_x
        print(f"Iteration {i+1}: x = {x_val:.6f}")
    
    print(f"Final Result: {x_val:.6f}")

def bisection_method(fun_str, itr):
    x_sym = sy.Symbol('x')
    f = sy.sympify(fun_str)
    
    a = float(input("Enter interval start (a): "))
    b = float(input("Enter interval end (b): "))
    
    fa = float(f.subs(x_sym, a))
    fb = float(f.subs(x_sym, b))
    
    if fa * fb >= 0:
        print("Error: f(a) and f(b) must have opposite signs.")
        return
        
    print("\nBisection Iterations:")
    for i in range(itr):
        c = (a + b) / 2
        fc = float(f.subs(x_sym, c))
        print(f"Iteration {i+1}: c = {c:.6f}, f(c) = {fc:.6f}")
        
        if fc == 0:
            break
        elif fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    
    print(f"Final Result: {c:.6f}")

def secant_method(fun_str, itr):
    x_sym = sy.Symbol('x')
    f = sy.sympify(fun_str)
    
    x0 = float(input("Enter first point (x0): "))
    x1 = float(input("Enter second point (x1): "))
    
    print("\nSecant Iterations:")
    for i in range(itr):
        f0 = float(f.subs(x_sym, x0))
        f1 = float(f.subs(x_sym, x1))
        
        if f1 - f0 == 0:
            print("Error: Division by zero in Secant method.")
            return
            
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        print(f"Iteration {i+1}: x = {x2:.6f}")
        
        x0, x1 = x1, x2
    
    print(f"Final Result: {x1:.6f}")

def false_position_method(fun_str, itr):
    x_sym = sy.Symbol('x')
    f = sy.sympify(fun_str)
    
    a = float(input("Enter interval start (a): "))
    b = float(input("Enter interval end (b): "))
    
    fa = float(f.subs(x_sym, a))
    fb = float(f.subs(x_sym, b))
    
    if fa * fb >= 0:
        print("Error: f(a) and f(b) must have opposite signs.")
        return
        
    print("\nFalse Position Iterations:")
    for i in range(itr):
        c = (a * fb - b * fa) / (fb - fa)
        fc = float(f.subs(x_sym, c))
        print(f"Iteration {i+1}: c = {c:.6f}, f(c) = {fc:.6f}")
        
        if abs(fc) < 1e-10:
            break
        elif fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    
    print(f"Final Result: {c:.6f}")

def cramer_method():
    print("\n--- Cramer's Method for Ax = B ---")
    n = int(input("Enter number of variables: "))
    
    A = []
    print(f"Enter the coefficients matrix A ({n}x{n}):")
    for i in range(n):
        row = list(map(float, input(f"Row {i+1} (space separated): ").split()))
        if len(row) != n:
            print("Error: Invalid row length.")
            return
        A.append(row)
    
    B = list(map(float, input(f"Enter the constant vector B ({n} values, space separated): ").split()))
    if len(B) != n:
        print("Error: Invalid vector length.")
        return
        
    A = np.array(A)
    B = np.array(B)
    det_A = np.linalg.det(A)
    
    if abs(det_A) < 1e-10:
        print("Error: Determinant is zero. No unique solution.")
        return
        
    results = []
    for i in range(n):
        Ai = A.copy()
        Ai[:, i] = B
        det_Ai = np.linalg.det(Ai)
        results.append(det_Ai / det_A)
    
    print("\nSolutions:")
    for i, res in enumerate(results):
        print(f"x{i+1} = {res:.6f}")

if __name__ == "__main__":
    default_function()
