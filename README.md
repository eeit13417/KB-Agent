# US Labor Law Assistant

[![CI](https://github.com/eeit13417/KB-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/eeit13417/KB-Agent/actions/workflows/ci.yml)

**Live demo:** https://kb-agent-fbigemfs4q-uc.a.run.app

A retrieval-augmented support agent for U.S. federal labor regulations. It answers questions about wages, hours, overtime, family and medical leave, child labor and workplace safety, cites the exact regulation section behind every claim, and says so when the knowledge base has no answer.

**Evaluation:** on a hand-reviewed set of 117 questions, accuracy rose from 66% to 83% over four measured improvement rounds, one of them rejected. Method, judge calibration and every round are in [eval/README.md](eval/README.md).
