def containsDuplicate(nums):
    # A Set uses a Hash Table under the hood. 
    # Checking if something exists in a Set takes O(1) instant time.
    seen_numbers = set()
    
    for num in nums:
        if num in seen_numbers:
            return True # Duplicate found instantly!
        seen_numbers.add(num)
        
    return False # No duplicates exist

print("Testing O(1) Hash Set Lookups...")
print(f"Array: [1, 2, 3, 1] -> Has Duplicates: {containsDuplicate([1, 2, 3, 1])} (Expected: True)")
print(f"Array: [1, 2, 3, 4] -> Has Duplicates: {containsDuplicate([1, 2, 3, 4])} (Expected: False)")