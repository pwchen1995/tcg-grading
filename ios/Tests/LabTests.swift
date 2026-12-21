import Foundation

// 設定 →「實驗室」的條紋掃描開關：預設關；完成頁只有開關開著、而且還沒按「不用了」才問；問的話不說能找到傷。
func labTests() {
    test("實驗室：條紋掃描預設關（沒設定過就是關）") {
        expect(Lab.fringeDefault == false)
        let suite = "tcg-lab-test-\(UUID().uuidString)"
        let d = UserDefaults(suiteName: suite)!
        expect(Lab.fringeOn(d) == false, "沒設定過應該是關")
        d.set(true, forKey: Lab.fringeKey)
        expect(Lab.fringeOn(d) == true, "打開以後應該是開")
        d.set(false, forKey: Lab.fringeKey)
        expect(Lab.fringeOn(d) == false)
        d.removePersistentDomain(forName: suite)
        // 和其他設定（Mac 的位址、鏡頭）用不同的名字
        expect(Lab.fringeKey != "serverAddress" && Lab.fringeKey != LensChoice.key)
    }
    test("完成頁：開關關著不問條紋影片；開著才問，按了「不用了」就不問") {
        expect(ScanFlow.offersFringe(labOn: false, dismissed: false) == false)
        expect(ScanFlow.offersFringe(labOn: false, dismissed: true) == false)
        expect(ScanFlow.offersFringe(labOn: true, dismissed: false) == true)
        expect(ScanFlow.offersFringe(labOn: true, dismissed: true) == false)
    }
    test("條紋影片的說明不說能找到傷、要說對評分沒有幫助") {
        let text = Lab.fringeOfferTitle + Lab.fringeOfferBody + Lab.fringeNote
        for word in ["凹痕", "刮痕", "指紋", "找", "傷"] { expect(!text.contains(word), "說明裡有「\(word)」") }
        expect(Lab.fringeNote.contains("沒有幫助"))
        expect(Lab.fringeOfferBody.contains("開發"))
    }
}

// 更新前就錄過條紋影片、開關又是關的（更新後的預設）：不上傳、完成頁要說一聲，傳完搬到「條紋影片」資料夾留著。
func strayFringeTests() {
    test("開關關著：條紋影片不上傳，其他照常；開著才上傳") {
        for s in Slot.allCases {
            expect(ScanFlow.uploads(s, labOn: true), "開著時 \(s.rawValue) 應該上傳")
            expect(ScanFlow.uploads(s, labOn: false) == !s.isFringe, "關著時 \(s.rawValue) 錯了")
        }
    }
    test("開關關著、草稿裡有條紋影片：完成頁列出來；開著或沒有就不列") {
        let have: Set<Slot> = [.front, .frontSweep, .frontFringe, .backFringe]
        expect(ScanFlow.strayFringe(have: have, labOn: false) == [.frontFringe, .backFringe])
        expect(ScanFlow.strayFringe(have: [.front, .backFringe], labOn: false) == [.backFringe])
        expect(ScanFlow.strayFringe(have: have, labOn: true).isEmpty)
        expect(ScanFlow.strayFringe(have: [.front, .back], labOn: false).isEmpty)
    }
    test("完成頁那一行：說幾段、不會上傳、傳完放哪裡") {
        let t = ScanFlow.strayFringeText(2)
        expect(t.contains("2 段") && t.contains("不會上傳") && t.contains(Draft.labFolderName), t)
        for word in ["凹痕", "刮痕", "指紋", "AirDrop", "fringe"] { expect(!t.contains(word), "那一行有「\(word)」") }
    }
}
