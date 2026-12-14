## MBPP exclusion audit
Of 374 rows, 207 remain. Each of the 167 drops has one primary reason, in priority order. ID overlap accounts for 108, exact normalized text for 1, shared function name for 25, similarity alone for 24 and ambiguous function interfaces for 9. Flags overlap. See audit/dedup.json for every matching ID, both texts and secondary flags.

Similarity is Jaccard intersection over union of lowercase alphanumeric word trigram sets after removing examples starting at assert or >>>. The cutoff is inclusive at 0.50. Five closest similarity-only exclusions follow.

|Train|Matched task|Jaccard|Training text|Evaluation text|
|---|---|---|---|---|
|662|Mbpp/71, Mbpp/141|0.5|Write a function to sort a list in a dictionary.| Write a function to sort a list of elements. assert comb_sort([5, 15, 37, 25, 79]) == [5, 15, 25, 37, 79] |
|671|Mbpp/311|0.5|Write a python function to set the right most unset bit.| Write a python function to set the left most unset bit. assert set_left_most_unset_bit(10) == 14 |
|688|Mbpp/124|0.5|Write a function to get the length of a complex number.| Write a function to get the angle of a complex number. assert math.isclose(angle_complex(0,1j), 1.5707963267948966, rel_tol=0.001) |
|868|Mbpp/90, Mbpp/562|0.5|Write a python function to find the length of the last word in a given string.| Write a python function to find the length of the longest word. assert len_log(["python","PHP","bigdata"]) == 7 |
|887|Mbpp/600|0.5|Write a python function to check whether the given number is odd or not using bitwise operator.| Write a python function to check whether the given number is even or not. assert is_Even(1) == False |
