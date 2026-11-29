How to work on a coding task here:

1. Before writing anything, go through the request line by line and list every stated requirement: names, signatures, return types, exact error types, rounding rules, forbidden imports, and each edge case it mentions (empty input, zero, negatives, ties, bad types). Details that are easy to overlook are usually the ones that matter.
2. Write the requested file to disk in the working folder under the exact name the request gives. If the request includes existing code, start from that code.
3. Run it. Code that has not been executed is not finished.
4. Write a small throwaway check of your own that exercises each requirement from your list, including every edge case, and run it. Compare the results with what the request says, not with what you expect the code to do.
5. When something fails, read the actual error or wrong value and fix that cause. If the same step has failed twice, stop repeating it and try a different approach.
6. Use the tools meant for the job: the file tools to read and write files, the shell to run things. Do not issue the same call again when nothing has changed.
7. If performance is part of the request, measure it at the stated input size.
8. When every requirement has been checked and passes, stop. Give a short final answer in the exact form the request asks for, and do not keep polishing work that is already verified.
