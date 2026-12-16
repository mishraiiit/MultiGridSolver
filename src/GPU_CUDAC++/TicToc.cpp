/*
    Description : This file contains the TicToc class which can be used to time
    a piece of code.

    @author : mishraiiit
*/

#ifndef TIC_TOC
#define TIC_TOC
#include <chrono>
#include <ctime>
#include <iostream>
#include <stdio.h>

class TicToc {
    public:
        std::chrono::time_point<std::chrono::steady_clock> start, end;
        std::string s;
        int level;
        TicToc(std::string s, int level) : s(s), level(level) {

        }
        void tic() {
            start = std::chrono::steady_clock::now();            
        }

        void toc() {
            end = std::chrono::steady_clock::now();
            std::chrono::duration<float> diff = end-start;
            std::string label = "\033[1;34m[time] \033[0m" + s;
            for(int i = 0; i < level; i++) {
                fprintf(stderr, " ");            
            }
            while(label.size() < 60)
                label = label + ' ';
            fprintf(stderr, "%s : %lf\n", label.c_str(), diff.count());            
        }
};

#endif