def twoSum(numbers, target):
    # Initialize two pointers at the extreme ends of the array
    left = 0
    right = len(numbers) - 1
    
    while left < right:
        current_sum = numbers[left] + numbers[right]
        
        if current_sum == target:
            return [left + 1, right + 1] # Problem requires 1-indexed output
        elif current_sum < target:
            # Sum is too small, move the left pointer up to increase the sum
            left += 1
        else:
            # Sum is too large, move the right pointer down to decrease the sum
            right -= 1
            
    return []

# Test the function
print("Testing Two-Pointers...")
print(f"Result for numbers=[2, 7, 11, 15], target=9 : {twoSum([2, 7, 11, 15], 9)}")
print(f"Result for numbers=[2, 3, 4], target=6 : {twoSum([2, 3, 4], 6)}")