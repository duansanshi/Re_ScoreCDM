def uniform_descending_list(t):
    return [round(x) for x in 
            list(reversed([i * (49 / (t - 1)) for i in range(t)]))]
print(uniform_descending_list(5))

import random

def get_random_values_desc(n, k):
    if k > n - 1:
        raise ValueError(f"错误：无法从 {n-1} 个可选值中抽出 {k} 个不重复的值。")
    if k <= 0 or n <= 1:
        return []

    result = random.sample(range(1, n), k)
    result.sort(reverse=True)
    return [49] + result
print(get_random_values_desc(49,3))