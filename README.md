# US Labor Law Assistant

[![CI](https://github.com/eeit13417/KB-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/eeit13417/KB-Agent/actions/workflows/ci.yml)

**Live demo:** https://kb-agent-fbigemfs4q-uc.a.run.app (it sleeps when idle: the first page load or question can take about a minute)

A retrieval-augmented support agent for U.S. federal labor regulations. It answers questions about wages, hours, overtime, family and medical leave, child labor and workplace safety, cites the exact regulation section behind every claim, and says so when the knowledge base has no answer.

**Evaluation:** on a hand-reviewed set of 117 questions, accuracy rose from 66% to 87% (mean of three runs) over twelve measured improvement rounds, five of them rejected; the last point comes from a review of the reference answers, not from a change to the system. Method, judge calibration and every round are in [eval/README.md](eval/README.md).
