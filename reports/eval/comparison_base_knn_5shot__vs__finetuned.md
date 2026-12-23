# finetuned vs base_knn_5shot

## test (n=180)

- accuracy: 0.911 -> 0.906 (diff -0.006, 95% CI [-0.044, +0.033])
- fixed by finetuned: 6   broken by finetuned: 7   both right: 157   both wrong: 10
- McNemar exact p = 1

### Helped (regressions fixed)

- `ledgar-train-28201` gold **Authorizations** | base_knn_5shot: Authority | finetuned: Authorizations  
  > The execution and delivery of this Agreement by Borrower and the performance of the transactions contemplated by this Agreement have been duly authorized by Borrower by all necessary action on the part of Borrower. Borrower has delivered to
- `ledgar-train-40198` gold **Enforceability** | base_knn_5shot: INVALID | finetuned: Enforceability  
  > Actavis admits, solely with respect to the Actavis ANDA, the Actavis Product and the Pending Litigation, that the Litigated Patents, and all the claims contained therein, are valid and enforceable.
- `ledgar-train-32503` gold **Authorizations** | base_knn_5shot: Organization & Existence | finetuned: Authorizations  
  > The Company has all requisite corporate power and, except for the filing of the Certificate of Designation with the Secretary of State of the State of Delaware, has taken all requisite action on the part of the Company, its officers, direct
- `ledgar-train-37178` gold **Authorizations** | base_knn_5shot: Organization & Existence | finetuned: Authorizations  
  > All limited partnership action on the part of such TCV Holder necessary for the authorization, execution, delivery and performance by such TCV Holder of this Agreement, and the consummation of the transactions contemplated hereby, has been 
- `ledgar-train-4895` gold **Consents & Approvals** | base_knn_5shot: Compliance with Laws | finetuned: Consents & Approvals  
  > No approval, consent, exemption, authorization, or other action by, or notice to, or filing with, any Governmental Authority or any other Person (each, a " Consent "), is necessary or required in connection with the issuance and sale of the
- `ledgar-train-52811` gold **Authorizations** | base_knn_5shot: Consents & Approvals | finetuned: Authorizations  
  > The authorization for the issuance of the securities comprising the Units and the use of the Memorandum and all corporate proceedings and other legal matters incident thereto and to this Agreement shall be reasonably satisfactory in all res

### Hurt (new regressions)

- `ledgar-train-53356` gold **Authority** | base_knn_5shot: Authority | finetuned: Authorizations  
  > The SOJA Shareholder has the right, power, authority and capacity to execute and deliver this Agreement to which such SOJA Shareholder is party, to consummate the transactions contemplated by this Agreement, and to perform such SOJA Shareho
- `ledgar-train-2367` gold **Amendments** | base_knn_5shot: Amendments | finetuned: Consents & Approvals  
  > No amendment or waiver of any provision of this Agreement or any other Loan Document, and no consent to any departure by Borrower therefrom shall be effective unless in writing signed by Lender and Borrower, and each such waiver or consent 
- `ledgar-train-28527` gold **Successors & Binding Effect** | base_knn_5shot: Successors & Binding Effect | finetuned: Counterparts  
  > This Agreement shall become effective when it shall have been executed by the Borrower and the Administrative Agent and when the Administrative Agent shall have received counterparts hereof which, when taken together, bear the signatures of
- `ledgar-train-54592` gold **Authority** | base_knn_5shot: Authority | finetuned: Authorizations  
  > (a) Each of the Lender Parties hereby irrevocably appoints JPMCB to act on its behalf as the Administrative Agent hereunder and under the other Loan Documents and authorizes the Administrative Agent to take such actions on its behalf and to
- `ledgar-train-3602` gold **Taxes** | base_knn_5shot: Taxes | finetuned: Withholding  
  > The consideration and payment set forth in Section 4.03 shall be paid without deduction of any taxes levied against such consideration and payment imposed by any applicable tax authority; provided, however, that each Party is responsible fo
- `ledgar-train-7252` gold **Authority** | base_knn_5shot: Authority | finetuned: Authorizations  
  > Each of the Lenders and the Issuing Banks hereby irrevocably appoints the Administrative Agent as its agent and authorizes the Administrative Agent to take such actions on its behalf, including execution of the other Financing Documents, an
- `ledgar-train-45881` gold **Amendments** | base_knn_5shot: Amendments | finetuned: Consents & Approvals  
  > No amendment to or waiver of any provision of this Security Agreement, nor consent to any departure by any Grantor from its obligations under this Security Agreement, shall in any event be effective unless the same shall be in writing and s

## challenge (n=40)

- accuracy: 0.975 -> 1.000 (diff +0.025, 95% CI [+0.000, +0.075])
- fixed by finetuned: 1   broken by finetuned: 0   both right: 39   both wrong: 0
- McNemar exact p = 1

### Helped (regressions fixed)

- `challenge-10` gold **Authorizations** | base_knn_5shot: Authority | finetuned: Authorizations  
  > The execution, delivery and performance by the Company of this Agreement have been duly authorized by all necessary corporate action on the part of the Company, including the approval of its Board of Directors, and no other corporate procee

### Hurt (new regressions)

_none_

