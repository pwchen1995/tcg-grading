import Foundation
lensPickTests()
#if !BEFORE
planTests()
flowTests()
labTests()
strayFringeTests()
#endif
print(failures == 0 ? "ALL PASSED" : "\(failures) FAILED")
exit(failures == 0 ? 0 : 1)
