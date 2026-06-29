"""
Find one vector perpendicular to a given 3D vector.

Nomenclature used throughout this file:
    input_vector:
        The original 3D vector given by the user.

    perpendicular_vector_result:
        The 3D vector constructed by the program so that it is perpendicular
        to input_vector.

    component:
        One scalar entry of a vector.

    x, y, z:
        The three components of input_vector.

    dot product:
        The scalar value x1*x2 + y1*y2 + z1*z2. A zero dot product means two
        nonzero vectors are perpendicular.

Problem statement:
    Given a nonzero 3D vector input_vector = (x, y, z), construct another
    nonzero vector perpendicular_vector_result = (a, b, c) such that:

        input_vector . perpendicular_vector_result = x*a + y*b + z*c = 0

Method:
    This program uses the "zero one component" approach discussed in the
    interview:

    1. Find the component of input_vector with the smallest absolute value.
    2. Set that same component to zero in perpendicular_vector_result.
    3. Apply the 2D perpendicular rule to the remaining two components:

           (a, b) -> (-b, a)

Reasoning:
    If input_vector = (x, y, z) and the smallest component is y, then set the
    y-component of perpendicular_vector_result to zero:

        perpendicular_vector_result = (-z, 0, x)

    The dot product becomes:

        input_vector . perpendicular_vector_result
        = x*(-z) + y*0 + z*x
        = -xz + xz
        = 0

    The same idea works if x or z is the smallest component.

Why choose the smallest component?
    If one component is set to zero, the other two components of input_vector
    are used to build perpendicular_vector_result. Choosing the smallest
    component helps avoid zeroing out a direction that would leave too little
    information in the remaining pair. For any finite nonzero vector, this
    construction produces a finite nonzero perpendicular vector.

Example:
    Input vector:  (2, 1, 3)
    Smallest component: y, because abs(1) is smallest.

    Set y = 0 in the perpendicular vector and use the remaining components
    x = 2 and z = 3:

        perpendicular_vector_result = (-z, 0, x) = (-3, 0, 2)

    Dot product check:

        (2, 1, 3) . (-3, 0, 2)
        = 2*(-3) + 1*0 + 3*2
        = -6 + 0 + 6
        = 0

Why inf and nan are rejected:
    The algorithm is intended for finite real-valued vectors. Infinite values
    and nan values do not behave like ordinary vector components in floating-
    point arithmetic. For example:

        inf * 0  -> nan
        inf - inf -> nan

    Because of this, accepting inf could make the dot product undefined even
    when the symbolic expression looks reasonable. Therefore, the code rejects
    inf, -inf, and nan using math.isfinite().

Edge cases handled:
    - Input must contain exactly three values.
    - Values must be numeric and finite, so nan, inf, and -inf are rejected.
    - The zero vector is rejected because it does not define a unique
      meaningful perpendicular direction.
    - Axis-aligned vectors such as (1, 0, 0) are handled.
    - Negative values, decimal values, and scientific notation are handled.
    - Floating-point roundoff is considered during verification by using
      math.isclose instead of exact equality.
    - Very large finite values are verified using a scaled dot product to
      avoid overflow during multiplication.
"""

import math


def read_input_vector():
    """
    Read a 3D vector from user input.

    Returns:
        tuple[float, float, float]:
            The user-provided input_vector as three floating-point components.

    Raises:
        ValueError:
            Raised if the user does not enter exactly three values, if any
            value cannot be converted to a number, or if any value is not
            finite.

    Analysis:
        A vector in this problem must have exactly three components. This
        function accepts both spaces and commas as separators, so inputs such
        as "2 1 3" and "2, 1, 3" both work.

        Expressions such as "1+2" are rejected. The program accepts numeric
        vector components; it does not evaluate arithmetic expressions typed
        by the user.

        Infinite values and nan values are also rejected because they can
        produce undefined floating-point results such as inf * 0 = nan.
    """
    raw_input_text = input("Enter a 3D vector, for example 2 1 3 or 2, 1, 3: ")
    component_text_values = raw_input_text.replace(",", " ").split()

    if len(component_text_values) != 3:
        raise ValueError(
            f"Expected exactly 3 numbers, but got {len(component_text_values)}."
        )

    try:
        input_vector = tuple(float(component) for component in component_text_values)
    except ValueError as exc:
        raise ValueError("Each component must be a valid number.") from exc

    if not all(math.isfinite(component) for component in input_vector):
        raise ValueError("Components must be finite numbers. Do not use inf or nan.")

    return input_vector


def is_zero_vector(input_vector):
    """
    Check whether a 3D vector is the zero vector.

    Arguments:
        input_vector (tuple[float, float, float]):
            The vector to check.

    Returns:
        bool:
            True if all three components are exactly zero; otherwise False.

    Analysis:
        The zero vector is a special case. Every vector has dot product zero
        with it, so there is no unique meaningful perpendicular direction to
        return. This is why compute_perpendicular_vector rejects it.
    """
    return (
        input_vector[0] == 0.0
        and input_vector[1] == 0.0
        and input_vector[2] == 0.0
    )


def compute_dot_product(first_vector, second_vector):
    """
    Compute the dot product of two 3D vectors.

    Arguments:
        first_vector (tuple[float, float, float]):
            The first vector.
        second_vector (tuple[float, float, float]):
            The second vector.

    Returns:
        float:
            The scalar dot product first_vector . second_vector.

    Analysis:
        The dot product is used to verify perpendicularity. Two nonzero
        vectors are perpendicular when their dot product is zero.

        In floating-point arithmetic, the computed value may be very close to
        zero rather than exactly zero. For that reason, main() verifies the dot
        product using math.isclose instead of exact equality.

        This direct dot product is safe for ordinary-size values. For very
        large finite values, products such as 1e308 * 1e308 can overflow to
        inf. The program therefore uses compute_scaled_dot_product() for the
        actual perpendicularity verification.
    """
    return (
        first_vector[0] * second_vector[0]
        + first_vector[1] * second_vector[1]
        + first_vector[2] * second_vector[2]
    )


def compute_scaled_dot_product(first_vector, second_vector):
    """
    Compute a scaled dot product for numerically safer verification.

    Arguments:
        first_vector (tuple[float, float, float]):
            The first vector.
        second_vector (tuple[float, float, float]):
            The second vector.

    Returns:
        float:
            The dot product after both vectors are scaled by the same positive
            value.

    Analysis:
        The perpendicular vector construction only swaps and negates finite
        components, so it does not overflow by itself. The possible overflow
        occurs during verification, because the raw dot product multiplies
        components together.

        For example:

            1e308 * 1e308 -> inf
            inf - inf     -> nan

        To avoid this, both vectors are divided by the largest absolute
        component appearing in either vector before computing the dot product.
        Scaling both vectors by the same nonzero value does not change whether
        the true dot product is zero:

            if first_vector . second_vector = 0,
            then (first_vector / scale) . (second_vector / scale) = 0.

        This keeps the verification safe for very large finite inputs while
        preserving the original professor-style output vector.
    """
    scale = max(
        max(abs(component) for component in first_vector),
        max(abs(component) for component in second_vector),
    )

    if scale == 0.0:
        return 0.0

    scaled_first_vector = tuple(component / scale for component in first_vector)
    scaled_second_vector = tuple(component / scale for component in second_vector)

    return compute_dot_product(scaled_first_vector, scaled_second_vector)


def compute_vector_magnitude(input_vector):
    """
    Compute the magnitude of a 3D vector.

    Arguments:
        input_vector (tuple[float, float, float]):
            The vector whose magnitude is needed.

    Returns:
        float:
            The Euclidean magnitude sqrt(x^2 + y^2 + z^2).

    Analysis:
        The magnitude is printed for additional information. It is not needed
        to construct perpendicular_vector_result.

        math.hypot is used because it is more numerically stable than manually
        computing sqrt(x*x + y*y + z*z).
    """
    return math.hypot(input_vector[0], input_vector[1], input_vector[2])


def clean_vector_for_display(input_vector):
    """
    Remove negative zero from a vector before printing.

    Arguments:
        input_vector (tuple[float, float, float]):
            The vector to clean.

    Returns:
        tuple[float, float, float]:
            The same vector, but with any -0.0 displayed as 0.0.

    Analysis:
        Python floating-point arithmetic can produce -0.0. Mathematically,
        -0.0 and 0.0 are the same value, but 0.0 is clearer in output.
    """
    return tuple(0.0 if component == 0.0 else component for component in input_vector)


def compute_perpendicular_vector(input_vector):
    """
    Construct one nonzero vector perpendicular to a given nonzero 3D vector.

    Arguments:
        input_vector (tuple[float, float, float]):
            The input vector (x, y, z).

    Returns:
        tuple[float, float, float]:
            One valid perpendicular_vector_result.

    Raises:
        ValueError:
            Raised if input_vector is the zero vector.

    Analysis:
        The output is not unique. A nonzero 3D vector has infinitely many
        perpendicular vectors; they form a plane through the origin. This
        function returns one deterministic choice.

        The function first finds which component of input_vector has the
        smallest absolute magnitude. It sets the corresponding component of
        perpendicular_vector_result to zero. The other two output components
        are chosen using the 2D perpendicular transformation.

        Cases:
            If x is smallest:
                perpendicular_vector_result = (0, -z, y)
                dot = x*0 + y*(-z) + z*y = -yz + zy = 0

            If y is smallest:
                perpendicular_vector_result = (-z, 0, x)
                dot = x*(-z) + y*0 + z*x = -xz + zx = 0

            If z is smallest:
                perpendicular_vector_result = (-y, x, 0)
                dot = x*(-y) + y*x + z*0 = -xy + yx = 0

        If there is a tie for the smallest absolute value, Python's index
        method chooses the first occurrence, so the tie-breaking order is
        x before y before z. Any of the tied choices would still be valid.
    """
    if is_zero_vector(input_vector):
        raise ValueError(
            "The zero vector does not have a unique meaningful perpendicular vector."
        )

    x_component, y_component, z_component = input_vector
    absolute_components = (
        abs(x_component),
        abs(y_component),
        abs(z_component),
    )
    smallest_component_index = absolute_components.index(min(absolute_components))

    if smallest_component_index == 0:
        # Zero out x, then use the 2D perpendicular of (y, z): (-z, y).
        perpendicular_vector_result = (0.0, -z_component, y_component)
    elif smallest_component_index == 1:
        # Zero out y, then use the 2D perpendicular of (x, z): (-z, x).
        perpendicular_vector_result = (-z_component, 0.0, x_component)
    else:
        # Zero out z, then use the 2D perpendicular of (x, y): (-y, x).
        perpendicular_vector_result = (-y_component, x_component, 0.0)

    if is_zero_vector(perpendicular_vector_result):
        raise ValueError("Could not construct a nonzero perpendicular vector.")

    return clean_vector_for_display(perpendicular_vector_result)


def main():
    """
    Run the complete program.

    Arguments:
        None.

    Returns:
        None.

    Analysis:
        The program reads input_vector, constructs one
        perpendicular_vector_result, prints both vectors, and verifies
        perpendicularity using the dot product.

        The verification uses a scaled dot product and math.isclose rather
        than dot_product == 0. This is important because floating-point
        arithmetic can introduce small rounding errors. For example,
        mathematical identities such as a + b - a = b may fail
        computationally when a is much larger than b.

        The scaled dot product also avoids overflow when the input contains
        very large finite values such as 1e308.
    """
    try:
        input_vector = read_input_vector()
        perpendicular_vector_result = compute_perpendicular_vector(input_vector)
        dot_product_result = compute_dot_product(
            input_vector,
            perpendicular_vector_result,
        )
        scaled_dot_product_result = compute_scaled_dot_product(
            input_vector,
            perpendicular_vector_result,
        )

        print()
        print(f"Input vector       : {input_vector}")
        print(f"Perpendicular      : {perpendicular_vector_result}")

        if math.isfinite(dot_product_result):
            print(f"Dot product        : {dot_product_result:.12g}")
        else:
            print("Dot product        : overflowed during raw verification")

        print(f"Scaled dot product : {scaled_dot_product_result:.12g}")
        print(f"Magnitude of input : {compute_vector_magnitude(input_vector):.12g}")
        print(
            "Magnitude of result: "
            f"{compute_vector_magnitude(perpendicular_vector_result):.12g}"
        )

        if math.isclose(scaled_dot_product_result, 0.0, abs_tol=1e-9):
            print("Verification       : perpendicular")
        else:
            print("Verification       : check floating-point precision")

    except ValueError as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
