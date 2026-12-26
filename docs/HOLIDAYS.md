# Ethiopian holidays

`data/ethiopian_holidays.csv` holds 2023 to 2030. Do not edit it by hand. Change `training/ethiopian_calendar.py`, then run
`python scripts/make_holidays.py` and copy the file to `prediction-api/data/`. A test fails when the file and the code differ.

The training job needs holidays for the next 400 days. It stops with a clear message from late November 2029 if no year is added.

## Fixed days

These are fixed in the Ethiopian calendar and turned into Gregorian dates by a converter.

| Holiday | Ethiopian date | Gregorian date | Around the leap day |
|---|---|---|---|
| Enkutatash | 1 Meskerem | 11 September | 12 September in 2023 and 2027 |
| Meskel | 17 Meskerem | 27 September | 28 September in 2023 and 2027 |
| Timkat | 11 Tir | 19 January | 20 January in 2024 and 2028 |
| Genna | 29 Tahsas (28 after a leap day) | 7 January | does not move |
| Adwa | 23 Yekatit | 2 March | does not move |
| Patriots' Day | 27 Miyazya | 5 May | does not move |
| Labour Day | - | 1 May | does not move |

The Ethiopian leap day comes at the end of the Ethiopian year, in September of the year **before** a Gregorian leap year.
The Gregorian leap day in February cancels the shift, so from March on the dates are normal again.

## Moving days

- **Siklet and Fasika**: calculated with the Orthodox (Julian) Easter rule. They are certain, so not marked tentative.
- **Eid al-Fitr, Eid al-Adha, Mawlid**: they depend on the moon. 2023 to 2026 are the days on which Ethiopian news reported the
  celebration. 2027 to 2030 are estimates marked `tentative=true` and can move by a day or so. Update them every year.

| | Eid al-Fitr | Eid al-Adha | Mawlid |
|---|---|---|---|
| 2023 | 21 April | 28 June | 27 September |
| 2024 | 10 April | 16 June | 15 September |
| 2025 | 30 March | 6 June | 5 September |
| 2026 | 20 March | 27 May | 25 August |

## 28 May, Derg Downfall Day

It is in the file for 2023 and 2024 only. **We believe it is no longer a public holiday, but we could not read the law itself.**

- Proclamation 1334/2024 replaced the holiday list in the middle of 2024. A law firm (dmethiolawyers.com) says it has 12 closed
  holidays. The 12 other holidays in our file are exactly 12.
- The Python package `holidays` cites the same law and stops this day after 2024.
- A news digest (thisweekinet.substack.com, 24-30 May 2025) says the day was removed from the national list and was only observed in Tigray.
- Against: several general holiday websites still list it (officeholidays.com, edarabia.com). They may be out of date.

The owner should confirm this once. To bring the day back, change `year <= 2024` in `holidays_of_year`.

20 February (Martyrs' Day) and 9 December (Nations, Nationalities and Peoples' Day) are memorial days with normal work. They are not in the file.

## What was checked, on 26 December 2026

| Claim | How it was checked |
|---|---|
| All 98 rows | Every date is the same as in the package `holidays` 0.111. A test repeats this. For 2027-2030 moon days this proves nothing, because our estimates come from that package |
| New Year 12 September 2023, Meskel 28 September 2023, Timkat 20 January 2024 | Search results quoting timeanddate.com. Some websites wrongly say 11 September 2023 |
| Moon days 2023-2026 | Search results from ENA, Fana and allAfrica with those dates. 25 August 2026 comes from an allAfrica story of that day; some calendars say 26 August |
| 2027 and 2028 leap-year days, all Easter days after 2026 | Only calculated, and equal to the package |
| List of holidays in the law | Only second-hand. The text of the proclamation was not opened |

The network of the build machine did not allow opening these websites. The facts above come from search result summaries, not from the full pages.
