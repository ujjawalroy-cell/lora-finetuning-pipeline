# finetuned vs base_zero_shot

## test (n=180)

- accuracy: 0.778 -> 0.906 (diff +0.128, 95% CI [+0.072, +0.183])
- fixed by finetuned: 27   broken by finetuned: 4   both right: 136   both wrong: 13
- McNemar exact p = 3.4e-05

### Helped (regressions fixed)

- `ledgar-train-41035` gold **Taxes** | base_zero_shot: Compliance with Laws | finetuned: Taxes  
  > The Guarantor has filed all tax returns required to be filed and has paid all taxes shown thereon to be due, including interest and penalties, which are not being contested in good faith and by appropriate proceedings and has no information
- `ledgar-train-17663` gold **Capitalization** | base_zero_shot: Organization & Existence | finetuned: Capitalization  
  > As of the Closing Date but prior to the issuance of any Units pursuant to this Agreement, the authorized and issued and outstanding capital stock of the Company consists solely of (i) 200,000,000 shares of Common Stock, par value $0.001 per
- `ledgar-train-3191` gold **Vacations** | base_zero_shot: Benefits | finetuned: Vacations  
  > The Officer may take such weeks of vacation time as authorized by the Bank's personnel policies and at such periods during each year as the Chief Executive Officer of the Corporation and the Officer shall determine from time to time. The Of
- `ledgar-train-12203` gold **Vacations** | base_zero_shot: Benefits | finetuned: Vacations  
  > The Executive shall not be eligible to earn, and shall not earn, paid vacation or any other paid time off. Rather, the Company expects the CEO to determine for himself, consistent with his responsibilities, how much time can reasonably be s
- `ledgar-train-58762` gold **Benefits** | base_zero_shot: Termination | finetuned: Benefits  
  > Executive's medical and dental insurance benefits shall cease on July 31, 20 1 6, subject to Executive's right to continue his health insurance under COBRA. Executive's participation in all benefits and incidents of emp l oyment, including,
- `ledgar-train-2809` gold **Termination** | base_zero_shot: INVALID | finetuned: Termination  
  > The PRSUs are intended to align your long-term interests with the long-term interests of the Company. If you engage in certain activities discussed below, either during employment with the Company or after such employment terminates for any
- `ledgar-train-7320` gold **Withholding** | base_zero_shot: Taxes | finetuned: Withholding  
  > All Awards and payments under this Agreement are subject to withholding of all applicable taxes. Such withholding obligations shall be satisfied through amounts that the Participant is otherwise to receive upon settlement. In no event will 
- `ledgar-train-40483` gold **Withholding** | base_zero_shot: Taxes | finetuned: Withholding  
  > The Employer shall have the right to deduct from all amounts paid to a Participant in cash (whether under this Plan or otherwise) any amount required by law to be withheld in respect of Awards under this Plan as may be necessary in the opin

### Hurt (new regressions)

- `ledgar-train-54592` gold **Authority** | base_zero_shot: Authority | finetuned: Authorizations  
  > (a) Each of the Lender Parties hereby irrevocably appoints JPMCB to act on its behalf as the Administrative Agent hereunder and under the other Loan Documents and authorizes the Administrative Agent to take such actions on its behalf and to
- `ledgar-train-3602` gold **Taxes** | base_zero_shot: Taxes | finetuned: Withholding  
  > The consideration and payment set forth in Section 4.03 shall be paid without deduction of any taxes levied against such consideration and payment imposed by any applicable tax authority; provided, however, that each Party is responsible fo
- `ledgar-train-7252` gold **Authority** | base_zero_shot: Authority | finetuned: Authorizations  
  > Each of the Lenders and the Issuing Banks hereby irrevocably appoints the Administrative Agent as its agent and authorizes the Administrative Agent to take such actions on its behalf, including execution of the other Financing Documents, an
- `ledgar-train-9475` gold **Authority** | base_zero_shot: Authority | finetuned: Authorizations  
  > Landlord and Tenant each represent and warrant to the other that this Amendment has been duly authorized, executed and delivered by and on behalf of each party hereto and constitutes the valid and binding agreement of Landlord and Tenant in

## challenge (n=40)

- accuracy: 0.900 -> 1.000 (diff +0.100, 95% CI [+0.025, +0.200])
- fixed by finetuned: 4   broken by finetuned: 0   both right: 36   both wrong: 0
- McNemar exact p = 0.125

### Helped (regressions fixed)

- `challenge-09` gold **Authority** | base_zero_shot: Organization & Existence | finetuned: Authority  
  > The Seller has all requisite corporate power and authority to execute and deliver this Agreement, to perform its obligations hereunder and to consummate the transactions contemplated hereby.
- `challenge-10` gold **Authorizations** | base_zero_shot: Organization & Existence | finetuned: Authorizations  
  > The execution, delivery and performance by the Company of this Agreement have been duly authorized by all necessary corporate action on the part of the Company, including the approval of its Board of Directors, and no other corporate procee
- `challenge-12` gold **No Conflicts** | base_zero_shot: Compliance with Laws | finetuned: No Conflicts  
  > Neither the execution and delivery of this Agreement nor the consummation of the Merger will (a) violate any provision of the certificate of incorporation or bylaws of Parent, (b) result in a breach of or default under any material contract
- `challenge-14` gold **Taxes** | base_zero_shot: Compliance with Laws | finetuned: Taxes  
  > Each of the Company and its Subsidiaries has timely filed all income and other material tax returns required to be filed by it, and all taxes shown as due on such returns have been paid in full.

### Hurt (new regressions)

_none_

