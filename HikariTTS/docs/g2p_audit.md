# Does espeak's pronunciation cause word errors?

Compared espeak with misaki's US gold dictionary (local, from the VoiceBot venv) on our training text: 7124 of 10758 word types are in the dictionary (70.7% of word tokens). 391 word types disagree after coarse mapping (1.3% of covered tokens).

**single takes (100 test lines x4, best setting):** words espeak and the dictionary disagree on are wrong 12.5% of the time (6/48); words they agree on 1.9% (64/3408). Share of all wrong words that are disagreement words: 9%.

| word | wrong / seen | espeak | dictionary |
|---|---|---|---|
| grandpapa | 3/8 | ɡɹændpˈɑːpə | ɡɹˈændpəpˌɑ |
| ananias | 2/4 | ænˈeɪniəz | ˌænənˈIəs |
| they're | 1/4 | ðeɪɚ | ðɛɹ |

**training-line takes (1181 lines x4, old setting):** words espeak and the dictionary disagree on are wrong 8.9% of the time (39/440); words they agree on 3.2% (1172/36776). Share of all wrong words that are disagreement words: 3%.

| word | wrong / seen | espeak | dictionary |
|---|---|---|---|
| ugh | 4/4 | ˈʌɡ | ˈʌh |
| vivacity | 4/4 | vɪvˈæsᵻɾi | vəvˈæsəɾi |
| salutary | 3/4 | sˈæluːtˌɛɹi | sˈæljətˌɛɹi |
| bathos | 3/4 | bˈæθoʊz | bˈAθˌɑs |
| bolingbroke | 3/4 | bˈoʊlɪŋbɹˌoʊk | bˈɑlɪŋbɹˌʊk |
| chamois | 3/4 | tʃˈæmwɑː | ʃˈæmi |
| eighth | 2/4 | ˈeɪtθ | ˈAθ |
| proserpina | 2/4 | pɹˈoʊzɚpˌɪnə | pɹOsˈɜɹpənə |
| purified | 2/4 | pjˈʊɹɹᵻfˌaɪd | pjˈʊɹəfˌId |
| bowie | 2/4 | bˈoʊi | bˈWi |
| discomfiture | 2/4 | dɪskˈʌmfɪtʃɚ | dɪskˈʌmfəʧˌʊɹ |
| ungraciously | 2/4 | ʌŋɡɹˈeɪʃəsli | ˌʌnɡɹˈAʃəsli |
| yeah | 1/8 | jˈɛh | jˈɛə |
| beth | 1/4 | bˈɛθ | bˈAt |
| anna | 1/4 | ˈænə | ˈɑnə |

## Most frequent disagreements in the training text

| word | count | espeak | dictionary |
|---|---|---|---|
| yourself | 35 | jɔːɹsˈɛlf | jəɹsˈɛlf |
| necessary | 17 | nˈɛsᵻsɚɹi | nˈɛsəsˌɛɹi |
| toward | 15 | təwˈɔːɹd | tˈɔɹd |
| usual | 13 | jˈuːʒuːəl | jˈuʒəwəl |
| experience | 12 | ɛkspˈiəɹɪəns | ɪkspˈɪɹiəns |
| below | 11 | bᵻlˈoʊ | bəlˈO |
| madame | 11 | mˈædəm | mədˈɑm |
| they're | 11 | ðeɪɚ | ðɛɹ |
| somewhat | 10 | sˈʌmwʌt | sˈʌmhwˌɑt |
| engaged | 9 | ɛŋɡˈeɪdʒd | ɪnɡˈAʤd |
| la | 9 | lˌæ | lˌɑ |
| usually | 9 | jˈuːʒuːəli | jˈuʒəwəli |
| determined | 8 | dɪtˈɜːmɪnd | dətˈɜɹmənd |
| gradually | 8 | ɡɹˈædʒuːəli | ɡɹˈæʤəwəli |
| peculiar | 8 | pɪkjˈuːlɪɹ | pəkjˈuljəɹ |
| montgomery | 7 | mɑːntɡˈɑːmɚɹi | məntɡˈʌməɹi |
| positively | 7 | pˈɑːzᵻtˌɪvli | pˈɑzəɾəvli |
| direct | 6 | dᵻɹˈɛkt | dəɹˈɛkt |
| engagement | 6 | ɛŋɡˈeɪdʒmənt | ɪnɡˈAʤmᵊnt |
| individual | 6 | ˌɪndᵻvˈɪdʒuːəl | ˌɪndəvˈɪʤəwəl |
| pierre | 6 | pɪˈɛɹ | pˈɪɹ |
| ridiculous | 6 | ɹɪdˈɪkjʊləs | ɹədˈɪkjələs |
| samuel | 6 | sˈæmjuːl | sˈæmjəwəl |
| situation | 6 | sˌɪtʃuːˈeɪʃən | sˌɪʧəwˈAʃən |
| wherever | 6 | wɛɹˈɛvɚ | wəɹˈɛvəɹ |
| worry | 6 | wˈʌɹi | wˈɜɹi |
| curiosity | 5 | kjˌʊɹɹɪˈɔsᵻɾi | kjˌʊɹiˈɑsəɾi |
| direction | 5 | dᵻɹˈɛkʃən | dəɹˈɛkʃən |
| earl | 5 | ˈɜːl | ˈɜɹᵊl |
| encounter | 5 | ɛŋkˈaʊntɚ | ɪnkˈWntəɹ |
| experiment | 5 | ɛkspˈɛɹɪmənt | ɪkspˈɛɹəmənt |
| extraordinary | 5 | ɛkstɹˈɔːɹdɪnˌɛɹi | ɪkstɹˈɔɹdᵊnˌɛɹi |
| familiar | 5 | fəmˈɪlɪɹ | fəmˈɪljəɹ |
| intellectual | 5 | ˌɪntəlˈɛktʃuːəl | ˌɪntəlˈɛkʧəwəl |
| shone | 5 | ʃˈɑːn | ʃˈOn |
| actually | 4 | ˈæktʃuːəli | ˈækʧəwəli |
| anna | 4 | ˈænə | ˈɑnə |
| deuce | 4 | djˈuːs | dˈus |
| directly | 4 | dᵻɹˈɛktli | dəɹˈɛktli |
| grandpapa | 4 | ɡɹændpˈɑːpə | ɡɹˈændpəpˌɑ |
