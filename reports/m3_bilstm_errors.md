# Milestone 3 Error Analysis: BiLSTM on Few-NERD Test Set

## 1. Span Boundary Error (Partial Match)

- **Test Sentence #10** — *True 'Peru party' (Organization) vs Pred 'Union for Peru party' (Organization)*
  - **Tokens:** `He is a Congressman representing Cajamarca for the period 2006–2011 , and belongs to the Union for Peru party .`
  - **True BIO:** `O O O O O B-Location O O O O O O O O O O O B-Organization I-Organization O`
  - **Pred BIO:** `O O O O O B-Person O O O O O O O O O B-Organization I-Organization I-Organization I-Organization O`

- **Test Sentence #23** — *True 'Wii model' (Product) vs Pred 'Wii' (Product)*
  - **Tokens:** `Nintendo continued to sell the revised Wii model and the Wii Mini alongside the Wii U during the Wii U 's first release year .`
  - **True BIO:** `B-Organization O O O O O B-Product I-Product O O B-Product I-Product O O B-Product I-Product O O B-Product I-Product O O O O O`
  - **Pred BIO:** `B-Organization O O O O O B-Product O O O B-Product I-Product O O B-Product I-Product O O B-Product I-Product O O O O O`

- **Test Sentence #37** — *True 'Pakistan 's Arabian Sea coast' (Location) vs Pred 'Pakistan 's Arabian Sea' (Location)*
  - **Tokens:** `Gonu caused strong gusty winds and torrential rainfall along Pakistan 's Arabian Sea coast from Karachi to Gwadar .`
  - **True BIO:** `B-Event O O O O O O O O B-Location I-Location I-Location I-Location I-Location O B-Location O B-Location O`
  - **Pred BIO:** `O O O O O O O O O B-Location I-Location I-Location I-Location O O B-Location O B-Location O`

## 2. Entity Type Confusion (Exact Span, Wrong Class)

- **Test Sentence #5** — *Span 'Elin Hilderbrand' labeled Art instead of Person*
  - **Tokens:** `Elin Hilderbrand is an American writer mostly of romance novels .`
  - **True BIO:** `B-Person I-Person O O B-Location O O O O O O`
  - **Pred BIO:** `B-Art I-Art O O B-Location O O O O O O`

- **Test Sentence #10** — *Span 'Cajamarca' labeled Person instead of Location*
  - **Tokens:** `He is a Congressman representing Cajamarca for the period 2006–2011 , and belongs to the Union for Peru party .`
  - **True BIO:** `O O O O O B-Location O O O O O O O O O O O B-Organization I-Organization O`
  - **Pred BIO:** `O O O O O B-Person O O O O O O O O O B-Organization I-Organization I-Organization I-Organization O`

- **Test Sentence #12** — *Span 'England' labeled Location instead of Organization*
  - **Tokens:** `The lowest match aggregate in ODI history for England is 91 scored at the 1979 Cricket World Cup against Canada .`
  - **True BIO:** `O O O O O O O O B-Organization O O O O O O B-Event I-Event I-Event O B-Organization O`
  - **Pred BIO:** `O O O O O B-Location O O B-Location O O O O O O B-Event I-Event I-Event O B-Location O`

## 3. Out-of-Vocabulary (OOV) Entity Miss

- **Test Sentence #5** — *Unseen token(s) in 'Elin Hilderbrand' (Person) caused missed/wrong tag*
  - **Tokens:** `Elin Hilderbrand is an American writer mostly of romance novels .`
  - **True BIO:** `B-Person I-Person O O B-Location O O O O O O`
  - **Pred BIO:** `B-Art I-Art O O B-Location O O O O O O`

- **Test Sentence #10** — *Unseen token(s) in 'Cajamarca' (Location) caused missed/wrong tag*
  - **Tokens:** `He is a Congressman representing Cajamarca for the period 2006–2011 , and belongs to the Union for Peru party .`
  - **True BIO:** `O O O O O B-Location O O O O O O O O O O O B-Organization I-Organization O`
  - **Pred BIO:** `O O O O O B-Person O O O O O O O O O B-Organization I-Organization I-Organization I-Organization O`

- **Test Sentence #13** — *Unseen token(s) in 'Beinn Eunaich' (Location) caused missed/wrong tag*
  - **Tokens:** `Somewhat hidden away by the Ben Cruachan range , it is usually climbed in conjunction with its neighbour Beinn Eunaich .`
  - **True BIO:** `O O O O O B-Location I-Location O O O O O O O O O O O B-Location I-Location O`
  - **Pred BIO:** `O O O O O B-Location I-Location O O O O O O O O O O O B-Person I-Person O`

## 4. False Negative (Entity Missed as O)

- **Test Sentence #3** — *Missed Product entity 'B-52'*
  - **Tokens:** `The B-52 pilot , Major Larry G. Messinger , later recalled ,`
  - **True BIO:** `O B-Product O O O B-Person I-Person I-Person O O O O`
  - **Pred BIO:** `O O O O O B-Person I-Person I-Person O O O O`

- **Test Sentence #35** — *Missed Organization entity 'r MedAmerica'*
  - **Tokens:** `She has since worked with homeless patients and holds the position of Management Consultant fo r MedAmerica .`
  - **True BIO:** `O O O O O O O O O O O O O O O B-Organization I-Organization O`
  - **Pred BIO:** `O O O O O O O O O O O O O O O O O O`

- **Test Sentence #37** — *Missed Event entity 'Gonu'*
  - **Tokens:** `Gonu caused strong gusty winds and torrential rainfall along Pakistan 's Arabian Sea coast from Karachi to Gwadar .`
  - **True BIO:** `B-Event O O O O O O O O B-Location I-Location I-Location I-Location I-Location O B-Location O B-Location O`
  - **Pred BIO:** `O O O O O O O O O B-Location I-Location I-Location I-Location O O B-Location O B-Location O`

## 5. False Positive (Spurious Entity Predicted)

- **Test Sentence #12** — *Falsely tagged 'ODI' as Location*
  - **Tokens:** `The lowest match aggregate in ODI history for England is 91 scored at the 1979 Cricket World Cup against Canada .`
  - **True BIO:** `O O O O O O O O B-Organization O O O O O O B-Event I-Event I-Event O B-Organization O`
  - **Pred BIO:** `O O O O O B-Location O O B-Location O O O O O O B-Event I-Event I-Event O B-Location O`

- **Test Sentence #16** — *Falsely tagged 'Experimental GPX1' as Other*
  - **Tokens:** `Experimental GPX1 deficiency amplifies certain aspects of aging , namely endothelial dysfunction , vascular remodeling , and invasion of leukocytes in cardiovascular tissue .`
  - **True BIO:** `O O O O O O O O O O O O O O O O O O O O O O O O`
  - **Pred BIO:** `B-Other I-Other O O O O O O O O O O O O O O O O O O O O O O`

- **Test Sentence #21** — *Falsely tagged 'Lawrence' as Person*
  - **Tokens:** `Lawrence claims that she was given cash , whereas Stephens claims that his life was threatened .`
  - **True BIO:** `O O O O O O O O O B-Person O O O O O O O`
  - **Pred BIO:** `B-Person O O O O O O O O B-Person O O O O O O O`

