#!/bin/zsh
# ios/Tests/taps.sh [測試名字…]
# 在模擬器上用真的觸控事件把每一顆按鈕點一遍（XCUITest，另外一個專案 ios/UITests/Taps.xcodeproj，不動 TCGGrader.xcodeproj）。
# 相機用替身（-debugPreview，和手機上一樣放大的預覽），Mac 用測試裡的假 Mac（127.0.0.1:18850）。
# SIM=<UDID>（一定要給，不自己挑）：會把那台模擬器上的 app 刪掉重裝，不要給它裝著要留的東西的模擬器。
# HEAVY：放在 xcodebuild 前面的指令（例如 "nice -n 15"）。給名字就只跑那幾個，例如 testBack。
set -e
HERE=${0:A:h}
OUT=${OUT:-$(mktemp -d)}
[[ -n $SIM ]] || { echo "要給 SIM=<UDID>（一台專門測試的、開著的模擬器：上面的 app 會刪掉重裝）"; exit 2 }
APP=com.kev7n.tcggrader
${=HEAVY} xcodebuild -quiet -project $HERE/../TCGGrader.xcodeproj -scheme TCGGrader -configuration Debug \
  -destination "id=$SIM" -derivedDataPath $OUT/app CODE_SIGNING_ALLOWED=NO build
xcrun simctl uninstall $SIM $APP
xcrun simctl install $SIM $OUT/app/Build/Products/Debug-iphonesimulator/TCGGrader.app
xcrun simctl spawn $SIM defaults write $APP serverAddress http://127.0.0.1:18850
xcrun simctl spawn $SIM defaults write $APP findMac -bool NO      # 不找家裡真的那台 Mac；測「自己找」的用 -debugMacs 假裝看到
export TEST_RUNNER_TAPS_DATA=$(xcrun simctl get_app_container $SIM $APP data)
rm -rf $OUT/taps.xcresult
${=HEAVY} xcodebuild -project $HERE/../UITests/Taps.xcodeproj -scheme Taps -destination "id=$SIM" -derivedDataPath $OUT/taps \
  -resultBundlePath $OUT/taps.xcresult -parallel-testing-enabled NO ${@/#/-only-testing:Taps/TapTests/} test > $OUT/taps.log 2>&1 || FAILED=1
sed -i '' -E '/127\.0\.0\.1/!s#http://[^/）" ]+#http://…#g' $OUT/taps.log      # 別的位址不留在紀錄裡
grep -E "error: -\[|^Test Case .*(passed|failed)|Executed [0-9]+ test|\*\* TEST|error:" $OUT/taps.log | sort -u
[[ -z $FAILED ]] && grep -q "TEST SUCCEEDED" $OUT/taps.log && { echo "ALL TAPS PASSED"; exit 0 }
echo "TAPS FAILED（整份紀錄：$OUT/taps.log）"
exit 1
