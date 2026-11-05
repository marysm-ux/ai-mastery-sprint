def twoSum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        difference = target - num
        if difference in seen:
            return [seen[difference], i]
        seen[num] = i

print("Testing Two Sum...")
print(f"Result for nums=[2, 7, 11, 15], target=9 : {twoSum([2, 7, 11, 15], 9)}")