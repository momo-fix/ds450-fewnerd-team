# Milestone 2 Error Analysis: HMM Baseline on Few-NERD Test Set

## 1. Span Boundary Error (Partial Match)

- **Test Sentence #12** — *True 'Cricket World Cup' (Event) vs Pred '1979 Cricket World Cup' (Event)*
  - **Tokens:** `The lowest match aggregate in ODI history for England is 91 scored at the 1979 Cricket World Cup against Canada .`
  - **True BIO:** `O O O O O O O O B-Organization O O O O O O B-Event I-Event I-Event O B-Organization O`
  - **Pred BIO:** `O O O O O O O O B-Location O O O O O B-Event I-Event I-Event I-Event O B-Location O`

- **Test Sentence #22** — *True 'amino acid' (Other) vs Pred 'amino acid degradation' (Other)*
  - **Tokens:** `Glutamine synthetase uses ammonia produced by nitrate reduction , amino acid degradation , and photorespiration .`
  - **True BIO:** `B-Other I-Other O B-Other O O O O O B-Other I-Other O O O O O`
  - **Pred BIO:** `B-Other I-Other O B-Other O O O O O B-Other I-Other I-Other O O O O`

- **Test Sentence #26** — *True 'Hidden Agenda At the Thirteenth Not' (Art) vs Pred 'Thirteenth Not' (Art)*
  - **Tokens:** `He went on to produce Kim Fowley and the BMX Bandits ( band ) Receiver Records ' album `` Hidden Agenda At the Thirteenth Not `` .`
  - **True BIO:** `O O O O O B-Person I-Person O O B-Organization I-Organization O O O B-Organization I-Organization O O O B-Art I-Art I-Art I-Art I-Art I-Art O O`
  - **Pred BIO:** `O O O O O B-Person I-Person O O B-Organization I-Organization O O O B-Organization I-Organization I-Organization O O B-Person I-Person O O B-Art I-Art O O`

## 2. Entity Type Confusion (Exact Span, Wrong Class)

- **Test Sentence #12** — *Span 'England' labeled Location instead of Organization*
  - **Tokens:** `The lowest match aggregate in ODI history for England is 91 scored at the 1979 Cricket World Cup against Canada .`
  - **True BIO:** `O O O O O O O O B-Organization O O O O O O B-Event I-Event I-Event O B-Organization O`
  - **Pred BIO:** `O O O O O O O O B-Location O O O O O B-Event I-Event I-Event I-Event O B-Location O`

- **Test Sentence #12** — *Span 'Canada' labeled Location instead of Organization*
  - **Tokens:** `The lowest match aggregate in ODI history for England is 91 scored at the 1979 Cricket World Cup against Canada .`
  - **True BIO:** `O O O O O O O O B-Organization O O O O O O B-Event I-Event I-Event O B-Organization O`
  - **Pred BIO:** `O O O O O O O O B-Location O O O O O B-Event I-Event I-Event I-Event O B-Location O`

- **Test Sentence #13** — *Span 'Beinn Eunaich' labeled Person instead of Location*
  - **Tokens:** `Somewhat hidden away by the Ben Cruachan range , it is usually climbed in conjunction with its neighbour Beinn Eunaich .`
  - **True BIO:** `O O O O O B-Location I-Location O O O O O O O O O O O B-Location I-Location O`
  - **Pred BIO:** `B-Person O O O O B-Location I-Location O O O O O O O O O O O B-Person I-Person O`

## 3. Out-of-Vocabulary (OOV) Entity Miss

- **Test Sentence #8** — *Unseen token(s) in 'Cnidaria' (Other) caused missed/wrong tag*
  - **Tokens:** `The Cnidaria are a group of animals found exclusively in aquatic and mostly marine environments .`
  - **True BIO:** `O B-Other O O O O O O O O O O O O O O`
  - **Pred BIO:** `O O O O O O O O O O O O O O O O`

- **Test Sentence #10** — *Unseen token(s) in 'Cajamarca' (Location) caused missed/wrong tag*
  - **Tokens:** `He is a Congressman representing Cajamarca for the period 2006–2011 , and belongs to the Union for Peru party .`
  - **True BIO:** `O O O O O B-Location O O O O O O O O O O O B-Organization I-Organization O`
  - **Pred BIO:** `O O O O O O O O O O O O O O O O O B-Location O O`

- **Test Sentence #11** — *Unseen token(s) in 'Wellingborough' (Location) caused missed/wrong tag*
  - **Tokens:** `He was born in Wellingborough , Northamptonshire , where he attended Victoria Junior School , Westfield Boys School and Sir Christopher Hatton School .`
  - **True BIO:** `O O O O B-Location O B-Location O O O O B-Organization I-Organization I-Organization O B-Organization I-Organization I-Organization O B-Organization I-Organization I-Organization I-Organization O`
  - **Pred BIO:** `O O O O O O B-Location O O O O B-Organization I-Organization I-Organization O B-Organization I-Organization I-Organization O O B-Person I-Person O O`

## 4. False Negative (Entity Missed as O)

- **Test Sentence #2** — *Missed Event entity 'C-USA play'*
  - **Tokens:** `They finished the season 14–19 , 9–9 in C-USA play to finish in seventh place .`
  - **True BIO:** `O O O O O O O O B-Event I-Event O O O O O O`
  - **Pred BIO:** `O O O O O O O O O O O O O O O O`

- **Test Sentence #3** — *Missed Product entity 'B-52'*
  - **Tokens:** `The B-52 pilot , Major Larry G. Messinger , later recalled ,`
  - **True BIO:** `O B-Product O O O B-Person I-Person I-Person O O O O`
  - **Pred BIO:** `O O O O O B-Person I-Person I-Person O O O O`

- **Test Sentence #8** — *Missed Other entity 'Cnidaria'*
  - **Tokens:** `The Cnidaria are a group of animals found exclusively in aquatic and mostly marine environments .`
  - **True BIO:** `O B-Other O O O O O O O O O O O O O O`
  - **Pred BIO:** `O O O O O O O O O O O O O O O O`

## 5. False Positive (Spurious Entity Predicted)

- **Test Sentence #13** — *Falsely tagged 'Somewhat' as Person*
  - **Tokens:** `Somewhat hidden away by the Ben Cruachan range , it is usually climbed in conjunction with its neighbour Beinn Eunaich .`
  - **True BIO:** `O O O O O B-Location I-Location O O O O O O O O O O O B-Location I-Location O`
  - **Pred BIO:** `B-Person O O O O B-Location I-Location O O O O O O O O O O O B-Person I-Person O`

- **Test Sentence #16** — *Falsely tagged 'endothelial dysfunction' as Other*
  - **Tokens:** `Experimental GPX1 deficiency amplifies certain aspects of aging , namely endothelial dysfunction , vascular remodeling , and invasion of leukocytes in cardiovascular tissue .`
  - **True BIO:** `O O O O O O O O O O O O O O O O O O O O O O O O`
  - **Pred BIO:** `O B-Other I-Other I-Other O O O O O O B-Other I-Other O O O O O O O B-Other I-Other I-Other I-Other O`

- **Test Sentence #16** — *Falsely tagged 'GPX1 deficiency amplifies' as Other*
  - **Tokens:** `Experimental GPX1 deficiency amplifies certain aspects of aging , namely endothelial dysfunction , vascular remodeling , and invasion of leukocytes in cardiovascular tissue .`
  - **True BIO:** `O O O O O O O O O O O O O O O O O O O O O O O O`
  - **Pred BIO:** `O B-Other I-Other I-Other O O O O O O B-Other I-Other O O O O O O O B-Other I-Other I-Other I-Other O`

