# API cost

| item | status | mode | requests | reserved_usd | actual_usd | input_tokens | output_tokens | reasoning_tokens |
|---|---|---|---|---|---|---|---|---|
| s07r_conn_gen | RECONCILED | standard | 1.0000 | 0.0174 | 0.0043 | 1560.0000 | 538.0000 | 74.0000 |
| s07r_conn_rev | RECONCILED | standard | 1.0000 | 0.0152 | 0.0026 | 1718.0000 | 174.0000 | 80.0000 |
| s07r_gen | RECONCILED | batch | 64.0000 | 0.5586 | 0.1518 | 99889.0000 | 40727.0000 | 6483.0000 |
| s07r_rev | RECONCILED | batch | 64.0000 | 0.4919 | 0.0876 | 109,227 | 13192.0000 | 6971.0000 |
| s07r_regen | RECONCILED | batch | 1.0000 | 0.0132 | 0.0026 | 2055.0000 | 632.0000 | 38.0000 |
| Stage 07 Revised total | – | – | – | – | 0.2488 | – | – | – |
| historical (Stages 06-06D) | – | – | – | – | 0.6708 | – | – | – |
| cumulative | – | – | – | – | 0.9196 | – | – | – |
| remaining safe application budget | – | – | – | – | 3.3804 | – | – | – |


Stage 07 Revised 0.2488 USD; cumulative 0.9196 USD; remaining safe 3.3804 USD

Every submission checked actual + unresolved reservations + worst-case new cost + safety reserve ≤ authorised budget and the Stage 07 Revised cap of 2.00 USD (entries prefixed s07r_).
