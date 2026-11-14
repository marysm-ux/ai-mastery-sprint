def twoSum(nums, target):
    # A Dictionary (Hash Map) stores Key-Value pairs: {number: index}
    # This allows O(1) instant lookups of both the value and its position.
    seen_map = {}
    
    for i, num in enumerate(nums):
        complement = target - num
        
        if complement in seen_map:
            return [seen_map[complement], i] # Instant O(1) match found!
            
        seen_map[num] = i
        
    return []

print("Testing O(1) Hash Map Key-Value Lookups (Two Sum)...")
print(f"Nums: [2, 7, 11, 15], Target: 9 -> Indices: {twoSum([2, 7, 11, 15], 9)} (Expected: [0, 1])")
print(f"Nums: [3, 2, 4], Target: 6 -> Indices: {twoSum([3, 2, 4], 6)} (Expected: [1, 2])")