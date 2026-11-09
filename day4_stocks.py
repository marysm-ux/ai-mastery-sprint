def maxProfit(prices):
    # Initialize variables to track the lowest price seen so far and the maximum profit
    min_price = float('inf') 
    max_profit = 0
    
    for current_price in prices:
        # If we find a new lower price, update our min_price (this is our hypothetical buy day)
        if current_price < min_price:
            min_price = current_price
            
        # Otherwise, check if selling at the current price yields a better profit
        elif current_price - min_price > max_profit:
            max_profit = current_price - min_price
            
    return max_profit

# Test cases
print("Testing Stock Profit Algorithm...")
print(f"Prices: [7, 1, 5, 3, 6, 4] -> Max Profit: {maxProfit([7, 1, 5, 3, 6, 4])} (Expected: 5)")
print(f"Prices: [7, 6, 4, 3, 1]    -> Max Profit: {maxProfit([7, 6, 4, 3, 1])} (Expected: 0)")